"""Interactive terminal chat CLI for SHRF / SHRF-Omega CausalLM checkpoints."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from shrf import SHRFForCausalLM, UniversalTokenizer, fast_mode


def _sample_next(logits: torch.Tensor, temperature: float, top_k: int | None) -> int:
    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())
    scaled = logits.float() / temperature
    if top_k is not None and 0 < top_k < scaled.shape[-1]:
        vals, _ = torch.topk(scaled, top_k, dim=-1)
        scaled = scaled.masked_fill(scaled < vals[..., -1:], -torch.inf)
    return int(torch.multinomial(scaled.softmax(dim=-1), num_samples=1).item())


@torch.inference_mode()
def generate_reply(
    model: SHRFForCausalLM,
    tokenizer: UniversalTokenizer,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int | None = 40,
    device: str = "cpu",
    stream_to_stdout: bool = True,
) -> str:
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with fast_mode(True):
        logits, cache = model.model.prefill(ids)
        eos_ids = {
            idx for idx in (model.config.eos_token_id, getattr(tokenizer, "eos_token_id", None))
            if idx is not None
        }
        for tok in ("<|im_end|>", "<|endoftext|>", "<eos>"):
            if tok in getattr(tokenizer, "_added", {}):
                eos_ids.add(tokenizer._added[tok])

        generated: list[int] = []
        printed_len = 0
        for _ in range(max_new_tokens):
            next_id = _sample_next(logits[0, -1], temperature, top_k)
            if next_id in eos_ids:
                break
            generated.append(next_id)
            if stream_to_stdout:
                text = tokenizer.decode(generated, skip_special_tokens=True)
                if len(text) > printed_len:
                    delta = text[printed_len:]
                    sys.stdout.write(delta)
                    sys.stdout.flush()
                    printed_len = len(text)
            step = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, cache, _ = model.model(step, cache, return_last_logits=True)

    full_text = tokenizer.decode(generated, skip_special_tokens=True)
    if stream_to_stdout and len(full_text) > printed_len:
        sys.stdout.write(full_text[printed_len:])
        sys.stdout.flush()
    if stream_to_stdout:
        sys.stdout.write("\n")
        sys.stdout.flush()
    return full_text


def run_chat(args: argparse.Namespace) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if not args.model.is_dir():
        raise FileNotFoundError(f"Model directory not found: {args.model}")
    torch.set_num_threads(max(1, args.threads))
    dtype = getattr(torch, args.dtype)
    print(f"Loading model from {args.model} ({args.dtype}, {args.device})...", flush=True)
    tokenizer = UniversalTokenizer.from_pretrained(args.model)
    model = SHRFForCausalLM.from_pretrained(args.model, map_location=args.device, dtype=dtype).eval()
    print(f"Ready! Layers: {len(model.model.blocks)} ({model.model.memory_mode}). "
          "Commands: /clear, /exit", flush=True)

    history: list[dict[str, str]] = []
    if args.system:
        history.append({"role": "system", "content": args.system})

    if args.prompt is not None:
        history.append({"role": "user", "content": args.prompt})
        prompt_text = tokenizer.apply_chat_template(history, add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer.encode(prompt_text, add_bos=True)
        sys.stdout.write("Assistant: ")
        sys.stdout.flush()
        generate_reply(
            model, tokenizer, prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=args.device,
            stream_to_stdout=True,
        )
        return

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_input:
            continue
        if user_input.lower() in ("/exit", "/quit", "exit", "quit"):
            break
        if user_input.lower() == "/clear":
            history = [{"role": "system", "content": args.system}] if args.system else []
            print("Conversation cleared.")
            continue

        history.append({"role": "user", "content": user_input})
        prompt_text = tokenizer.apply_chat_template(history, add_generation_prompt=True, tokenize=False)
        prompt_ids = tokenizer.encode(prompt_text, add_bos=True)
        sys.stdout.write("Assistant: ")
        sys.stdout.flush()
        reply = generate_reply(
            model, tokenizer, prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=args.device,
            stream_to_stdout=True,
        )
        history.append({"role": "assistant", "content": reply})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/SHRF-Math"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="float32")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--system", default=None)
    parser.add_argument("--prompt", default=None, help="Run single-turn non-interactive prompt and exit")
    args = parser.parse_args()
    run_chat(args)


if __name__ == "__main__":
    main()
