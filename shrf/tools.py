"""Verified tool execution integrated with live RecurrentCache streaming."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass

import torch

from .cache import RecurrentCache

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def safe_eval_math(expression: str) -> str:
    """Evaluate bounded arithmetic expressions safely via AST without exec/eval."""
    if len(expression) > 256:
        raise ValueError("Expression exceeds 256 characters")
    node = ast.parse(expression.strip(), mode="eval").body
    max_nodes = 64
    max_int_bits = 256
    max_float_mag = 1e100
    visited = 0

    def _check_num(val):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError("Only real int/float values are allowed")
        if isinstance(val, int):
            if val.bit_length() > max_int_bits:
                raise ValueError("Intermediate integer exceeds safe magnitude")
        else:
            if not math.isfinite(val) or abs(val) > max_float_mag:
                raise ValueError("Intermediate float exceeds safe magnitude")
        return val

    def _walk(cur):
        nonlocal visited
        visited += 1
        if visited > max_nodes:
            raise ValueError("Expression exceeds safe AST node limit")
        if isinstance(cur, ast.Constant) and isinstance(cur.value, (int, float)) and not isinstance(cur.value, bool):
            return _check_num(cur.value)
        if isinstance(cur, ast.UnaryOp) and isinstance(cur.op, (ast.USub, ast.UAdd)):
            val = _walk(cur.operand)
            return _check_num(-val if isinstance(cur.op, ast.USub) else val)
        if isinstance(cur, ast.BinOp) and type(cur.op) in _SAFE_OPS:
            left = _walk(cur.left)
            right = _walk(cur.right)
            if isinstance(cur.op, ast.Pow):
                if abs(right) > 128:
                    raise ValueError("Exponent out of safe range")
                if isinstance(left, int) and isinstance(right, int) and right > 0:
                    if left != 0 and left.bit_length() * right > max_int_bits:
                        raise ValueError("Power result exceeds safe integer magnitude")
                if left < 0 and isinstance(right, float) and not right.is_integer():
                    raise ValueError("Complex roots are not supported")
            try:
                out = _SAFE_OPS[type(cur.op)](left, right)
            except (OverflowError, ZeroDivisionError) as exc:
                raise ValueError(f"Arithmetic error in expression: {exc}") from exc
            return _check_num(out)
        raise ValueError("Unsupported operation in arithmetic tool")

    res = _walk(node)
    if isinstance(res, float) and res.is_integer():
        return str(int(res))
    return str(res)


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    result: str
    ok: bool


class ToolRegistry:
    """Extensible verified tool executor coupled with RecurrentCache EpisodicTier."""

    def __init__(self, *, arithmetic_engine=None):
        self._tools: dict[str, Callable[[dict, RecurrentCache | None], str]] = {}
        self.arithmetic = arithmetic_engine
        self.register("calculator", self._run_calculator)
        self.register("memory_write", self._run_memory_write)
        self.register("memory_read", self._run_memory_read)

    def register(self, name: str, fn: Callable[[dict, RecurrentCache | None], str]) -> None:
        self._tools[name] = fn

    def _run_calculator(self, args: dict, cache: RecurrentCache | None) -> str:
        del cache
        expr = str(args.get("expression", ""))
        if self.arithmetic is not None:
            try:
                return str(self.arithmetic.eval_expression(expr))
            except (SyntaxError, ValueError, ArithmeticError):
                pass
        return safe_eval_math(expr)

    def _run_memory_write(self, args: dict, cache: RecurrentCache | None) -> str:
        if cache is None or cache.episodic is None:
            raise RuntimeError("episodic memory is not attached to cache")
        key_text = str(args.get("key", ""))
        val_text = str(args.get("value", ""))
        key_vec = _text_to_vec(key_text)
        val_vec = _text_to_value_vec(val_text)
        cache.episodic.write(key_vec, val_vec)
        return f"stored key={key_text!r}"

    def _run_memory_read(self, args: dict, cache: RecurrentCache | None) -> str:
        if cache is None or cache.episodic is None:
            raise RuntimeError("episodic memory is not attached to cache")
        key_text = str(args.get("key", ""))
        key_vec = _text_to_vec(key_text)
        ep = cache.episodic.query(key_vec)
        if ep is None:
            matches = cache.episodic.nearest(key_vec, top_k=1, tolerance=0.15, cosine=True)
            if not matches:
                return "not_found"
            ep = matches[0].episode
        return _vec_to_text(ep.value)

    def execute(self, name: str, arguments: dict, cache: RecurrentCache | None = None) -> ToolCallRecord:
        fn = self._tools.get(name)
        if fn is None:
            return ToolCallRecord(name=name, arguments=arguments, result=f"error: unknown tool {name!r}", ok=False)
        try:
            out = str(fn(arguments, cache))
            return ToolCallRecord(name=name, arguments=arguments, result=out, ok=True)
        except Exception as exc:
            return ToolCallRecord(name=name, arguments=arguments, result=f"error: {exc}", ok=False)


def _text_to_vec(text: str, width: int = 128) -> torch.Tensor:
    """Encode an arbitrary-length UTF-8 key into a fixed-width collision-resistant vector."""
    if type(width) is not int or width < 64:
        raise ValueError(f"width must be an integer >= 64 (got {width!r})")
    raw = text.encode("utf-8")
    prefix_len = max(0, width - 64)
    prefix = [float(b) for b in raw[:prefix_len]] + [0.0] * max(0, prefix_len - len(raw))
    sketch = [0.0] * 32
    for idx, b in enumerate(raw):
        sketch[b & 31] += 1.0
        if idx > 0:
            sketch[((raw[idx - 1] * 31) ^ b) & 31] += 0.5
    digest = [float(b) for b in hashlib.sha256(raw).digest()]
    vec = (prefix + sketch + digest)[:width]
    if len(vec) < width:
        vec.extend([0.0] * (width - len(vec)))
    return torch.tensor(vec, dtype=torch.float32)


def _text_to_value_vec(text: str) -> torch.Tensor:
    """Losslessly encode full UTF-8 string bytes for exact episodic value storage."""
    raw = list(text.encode("utf-8"))
    return torch.tensor(raw, dtype=torch.uint8)


def _vec_to_text(vec: torch.Tensor) -> str:
    if vec.dtype == torch.uint8:
        return bytes(vec.tolist()).decode("utf-8", errors="replace")
    data = bytes(int(max(0, min(255, round(x)))) for x in vec.tolist() if round(x) > 0)
    return data.decode("utf-8", errors="replace")


@torch.inference_mode()
def generate_with_tools(
    model,
    tokenizer,
    prompt_ids: list[int],
    *,
    registry: ToolRegistry | None = None,
    cache: RecurrentCache | None = None,
    max_new_tokens: int = 128,
    max_tool_rounds: int = 4,
    temperature: float = 0.0,
    device: str | torch.device | None = None,
) -> tuple[str, list[ToolCallRecord], RecurrentCache]:
    """Stream generation inside a single RecurrentCache with inline verified tool execution.

    Unlike naive prompt-rebuilding loops, tool results are streamed directly into the
    existing recurrent state without re-prefilling prior context.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    decoder = getattr(model, "model", model)
    if device is None:
        embed = getattr(decoder, "embed", None)
        embed_w = getattr(embed, "weight", None)
        if isinstance(embed_w, torch.Tensor):
            device = embed_w.device
        else:
            first_param = next(decoder.parameters(), None) if hasattr(decoder, "parameters") else None
            device = first_param.device if first_param is not None else torch.device("cpu")
    reg = ToolRegistry() if registry is None else registry
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, cache = decoder.prefill(ids, cache)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    all_generated: list[int] = []
    tool_history: list[ToolCallRecord] = []
    rounds = 0
    remaining = max_new_tokens

    while remaining > 0:
        round_tokens: list[int] = []
        triggered = False
        while remaining > 0:
            step_logits = logits[0, -1]
            if temperature <= 0.0:
                if torch.isnan(step_logits).any():
                    raise ValueError("Non-finite (NaN) logits encountered during generation")
                next_id = int(step_logits.argmax(dim=-1).item())
            else:
                eff_temp = max(float(temperature), 1e-5)
                scaled = step_logits.float() / eff_temp
                if torch.isnan(scaled).any() or torch.isposinf(scaled).any():
                    raise ValueError("Non-finite logits encountered before sampling")
                finite_mask = torch.isfinite(scaled)
                if not finite_mask.any():
                    raise ValueError("All logits are non-finite before sampling")
                scaled = scaled - scaled[finite_mask].max()
                probs = scaled.softmax(dim=-1)
                if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
                    raise ValueError("Invalid probability distribution before sampling")
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            remaining -= 1
            if eos_id is not None and next_id == eos_id:
                all_generated.append(next_id)
                return tokenizer.decode(all_generated, skip_special_tokens=True), tool_history, cache

            round_tokens.append(next_id)
            all_generated.append(next_id)
            step = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, _, _ = decoder(step, cache, return_last_logits=True)

            text_so_far = tokenizer.decode(round_tokens, skip_special_tokens=False)
            match = _TOOL_CALL_RE.search(text_so_far)
            if match is not None and rounds < max_tool_rounds:
                rounds += 1
                try:
                    payload = json.loads(match.group(1))
                    t_name = str(payload.get("name", ""))
                    t_args = payload.get("arguments", {})
                    if not isinstance(t_args, dict):
                        t_args = {"value": t_args}
                    rec = reg.execute(t_name, t_args, cache)
                except json.JSONDecodeError as exc:
                    rec = ToolCallRecord(name="invalid", arguments={}, result=f"error: {exc}", ok=False)
                tool_history.append(rec)
                result_text = f"\n<tool_result>{rec.result}</tool_result>\n"
                result_ids = tokenizer.encode(result_text)
                all_generated.extend(result_ids)
                if result_ids:
                    res_tensor = torch.tensor([result_ids], dtype=torch.long, device=device)
                    logits, cache = decoder.prefill(res_tensor, cache)
                triggered = True
                break
        if not triggered:
            break

    return tokenizer.decode(all_generated, skip_special_tokens=True), tool_history, cache
