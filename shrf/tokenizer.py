"""Universal tokenizer adapter supporting byte-level, extensible vocabs, pure-Python BPE, and HF tokenizers."""
from __future__ import annotations

import json
import re
import unicodedata
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


class _ByteLevelBPEBackend:
    """Zero-dependency HuggingFace tokenizer.json (ByteLevel BPE) reader."""

    _SPLIT_RE = re.compile(r"'[sStTrRmMdD]|'ve|'ll|'re| ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|\s+")

    def __init__(self, tok_json: Path, tok_config: Path | None = None):
        data = json.loads(tok_json.read_text(encoding="utf-8"))
        model = data["model"]
        model_type = str(model.get("type", "BPE"))
        if model_type != "BPE":
            raise RuntimeError(
                f"Zero-dependency tokenizer fallback only supports BPE tokenizer.json (got {model_type!r}); "
                "install `tokenizers` or `transformers` to load SentencePiece/Unigram/WordPiece tokenizers."
            )
        self.vocab: dict[str, int] = {k: int(v) for k, v in model["vocab"].items()}
        self.id_to_token: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.added: dict[str, int] = {}
        self.special_ids: set[int] = set()
        for entry in data.get("added_tokens", ()):
            tid = int(entry["id"])
            content = entry["content"]
            self.added[content] = tid
            self.id_to_token[tid] = content
            if entry.get("special", False):
                self.special_ids.add(tid)

        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, item in enumerate(model.get("merges", ())):
            if isinstance(item, str):
                parts = tuple(item.split(" ", 1))
            else:
                parts = (item[0], item[1])
            self.bpe_ranks[parts] = rank
        self._cache: dict[str, tuple[str, ...]] = {}
        self._added_re = (
            re.compile("|".join(re.escape(k) for k in sorted(self.added, key=len, reverse=True)))
            if self.added
            else None
        )
        self._normalizer_cfg = data.get("normalizer")
        self._pretok_cfg = data.get("pre_tokenizer")

        self.bos_token_id = self._resolve_special(tok_config, "bos_token", ("<|startoftext|>", "<bos>", "<s>"))
        self.eos_token_id = self._resolve_special(tok_config, "eos_token", ("<|im_end|>", "<|endoftext|>", "<eos>", "</s>"))
        self.pad_token_id = self._resolve_special(tok_config, "pad_token", ("<|pad|>", "<pad>"))

    @staticmethod
    def _compile_hf_regex(pattern: str) -> re.Pattern:
        try:
            return re.compile(pattern)
        except re.error:
            try:
                import regex as third_party_regex

                return third_party_regex.compile(pattern)
            except (ImportError, Exception):
                # Translate common Unicode property classes for stdlib `re` fallback.
                adapted = (
                    pattern.replace(r"\p{L}", r"[^\W\d_]")
                    .replace(r"\p{N}", r"\d")
                    .replace(r"\P{L}", r"[\W\d_]")
                    .replace(r"\P{N}", r"\D")
                    .replace(r"\p{P}", r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]")
                    .replace(r"\p{S}", r"[+<=>^`|~]")
                    .replace(r"\p{Z}", r"\s")
                )
                try:
                    return re.compile(adapted)
                except re.error:
                    warnings.warn(
                        f"Unsupported HF pre_tokenizer regex {pattern!r} without the `regex` package; "
                        "falling back to GPT-2 pretokenization regex.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    return _ByteLevelBPEBackend._SPLIT_RE

    def _apply_normalizer(self, text: str, cfg: dict | None) -> str:
        if not cfg:
            return text
        ntype = cfg.get("type")
        if ntype in ("NFC", "NFKC", "NFD", "NFKD"):
            return unicodedata.normalize(ntype, text)
        if ntype == "Lowercase":
            return text.lower()
        if ntype == "Prepend":
            prepend = cfg.get("prepend", "")
            return prepend + text if text else text
        if ntype == "Sequence":
            for child in cfg.get("normalizers", ()):
                text = self._apply_normalizer(text, child)
            return text
        return text

    def _apply_pretokenizer(self, text: str, cfg: dict | None) -> list[str]:
        if not text:
            return []
        if not cfg:
            return self._SPLIT_RE.findall(text)
        ptype = cfg.get("type")
        if ptype == "Sequence":
            pieces = [text]
            for child in cfg.get("pretokenizers", ()):
                next_pieces: list[str] = []
                for p in pieces:
                    next_pieces.extend(self._apply_pretokenizer(p, child))
                pieces = next_pieces
            return pieces
        if ptype == "ByteLevel":
            if cfg.get("add_prefix_space") and not text.startswith(" "):
                text = " " + text
            if cfg.get("use_regex", True):
                return self._SPLIT_RE.findall(text)
            return [text]
        if ptype == "Split":
            pat_cfg = cfg.get("pattern") or {}
            if "Regex" in pat_cfg:
                rx = self._compile_hf_regex(pat_cfg["Regex"])
            elif "String" in pat_cfg:
                rx = re.compile(re.escape(pat_cfg["String"]))
            else:
                return [text]
            behavior = cfg.get("behavior", "Isolated")
            out: list[str] = []
            pos = 0
            pending_merge_next = False
            for m in rx.finditer(text):
                if m.start() > pos:
                    gap = text[pos:m.start()]
                    if pending_merge_next and out:
                        out[-1] += gap
                        pending_merge_next = False
                    else:
                        out.append(gap)
                if behavior != "Removed":
                    tok = m.group(0)
                    if tok:
                        if behavior == "MergedWithPrevious" and out:
                            out[-1] += tok
                        elif behavior == "MergedWithNext":
                            out.append(tok)
                            pending_merge_next = True
                        else:
                            out.append(tok)
                pos = m.end()
            if pos < len(text):
                tail = text[pos:]
                if pending_merge_next and out:
                    out[-1] += tail
                else:
                    out.append(tail)
            return [p for p in out if p]
        if ptype == "Digits":
            rx = re.compile(r"\d" if cfg.get("individual_digits", False) else r"\d+")
            out_d: list[str] = []
            pos = 0
            for m in rx.finditer(text):
                if m.start() > pos:
                    out_d.append(text[pos:m.start()])
                out_d.append(m.group(0))
                pos = m.end()
            if pos < len(text):
                out_d.append(text[pos:])
            return [p for p in out_d if p]
        return self._SPLIT_RE.findall(text)

    def _resolve_special(self, tok_config: Path | None, field: str, candidates: tuple[str, ...]) -> int | None:
        if tok_config is not None and tok_config.is_file():
            cfg = json.loads(tok_config.read_text(encoding="utf-8"))
            tok = cfg.get(field)
            if isinstance(tok, dict):
                tok = tok.get("content")
            if isinstance(tok, str) and tok in self.added:
                return self.added[tok]
            if isinstance(tok, str) and tok in self.vocab:
                return self.vocab[tok]
        for cand in candidates:
            if cand in self.added:
                return self.added[cand]
            if cand in self.vocab:
                return self.vocab[cand]
        return None

    def __len__(self) -> int:
        return max(self.id_to_token) + 1 if self.id_to_token else 0

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) < 2:
            self._cache[token] = word
            return word
        pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
        while pairs:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                if j < len(word) - 1 and word[j + 1] == second:
                    new_word.append(first + second)
                    i = j + 2
                else:
                    new_word.append(word[j])
                    i = j + 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = {(word[k], word[k + 1]) for k in range(len(word) - 1)}
        if len(self._cache) >= 65536:
            self._cache.clear()
        self._cache[token] = word
        return word

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        pos = 0
        for match in (self._added_re.finditer(text) if self._added_re is not None else ()):
            if match.start() > pos:
                ids.extend(self._encode_plain(text[pos : match.start()]))
            ids.append(self.added[match.group(0)])
            pos = match.end()
        if pos < len(text):
            ids.extend(self._encode_plain(text[pos:]))
        return ids

    def _encode_plain(self, chunk: str) -> list[int]:
        out: list[int] = []
        chunk = self._apply_normalizer(chunk, self._normalizer_cfg)
        for piece in self._apply_pretokenizer(chunk, self._pretok_cfg):
            encoded = "".join(self.b2u[b] for b in piece.encode("utf-8"))
            for bpe_tok in self._bpe(encoded):
                tid = self.vocab.get(bpe_tok)
                if tid is not None:
                    out.append(tid)
                else:
                    for ch in bpe_tok:
                        if ch in self.vocab:
                            out.append(self.vocab[ch])
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        pieces: list[str] = []
        byte_buf = bytearray()
        for tid in ids:
            if skip_special_tokens and tid in self.special_ids:
                continue
            tok = self.id_to_token.get(int(tid))
            if tok is None:
                continue
            if tok in self.added:
                if byte_buf:
                    pieces.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                pieces.append(tok)
            else:
                for ch in tok:
                    b = self.u2b.get(ch)
                    if b is not None:
                        byte_buf.append(b)
                    else:
                        if byte_buf:
                            pieces.append(byte_buf.decode("utf-8", errors="replace"))
                            byte_buf.clear()
                        pieces.append(ch)
        if byte_buf:
            pieces.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(pieces)


class UniversalTokenizer:
    """Zero-dependency byte/vocab tokenizer with optional Hugging Face backend."""

    def __init__(
        self,
        vocab: Sequence[str | bytes] | None = None,
        *,
        bos_token: str = "<bos>",
        eos_token: str = "<eos>",
        pad_token: str = "<pad>",
        backend=None,
    ):
        self._hf = backend
        if backend is not None:
            self.mode = "hf"
            self.bos_token_id = getattr(backend, "bos_token_id", None)
            self.eos_token_id = getattr(backend, "eos_token_id", None)
            self.pad_token_id = getattr(backend, "pad_token_id", None)
            self._tokens = []
            self._str_to_id = {}
            self._added = getattr(backend, "added", {})
            return

        if vocab is None:
            self.mode = "byte"
            self._tokens = [bytes([b]) for b in range(256)]
            self._special = {bos_token: 256, eos_token: 257, pad_token: 258}
            for tok in (bos_token, eos_token, pad_token):
                self._tokens.append(tok.encode("utf-8"))
            self.bos_token_id = self._special[bos_token]
            self.eos_token_id = self._special[eos_token]
            self.pad_token_id = self._special[pad_token]
            self._str_to_id = {}
            self._build_index()
        else:
            self.mode = "vocab"
            self._tokens = [t.encode("utf-8") if isinstance(t, str) else bytes(t) for t in vocab]
            self._special = {}
            self._str_to_id = {}
            for special_tok in (bos_token, eos_token, pad_token):
                raw = special_tok.encode("utf-8")
                if raw in self._tokens:
                    self._special[special_tok] = self._tokens.index(raw)
                else:
                    self._special[special_tok] = len(self._tokens)
                    self._tokens.append(raw)
            # Ensure lossless UTF-8 byte fallback for the first 256 single bytes when absent.
            existing = set(self._tokens)
            for b in range(256):
                raw = bytes([b])
                if raw not in existing:
                    self._tokens.append(raw)
                    existing.add(raw)
            self.bos_token_id = self._special[bos_token]
            self.eos_token_id = self._special[eos_token]
            self.pad_token_id = self._special[pad_token]
            self._build_index()

    def _build_index(self) -> None:
        self._bytes_to_id = {}
        self._max_len = 1
        for idx, raw in enumerate(self._tokens):
            if raw not in self._bytes_to_id:
                self._bytes_to_id[raw] = idx
            if len(raw) > self._max_len:
                self._max_len = len(raw)

    @property
    def vocab_size(self) -> int:
        if self._hf is not None:
            if hasattr(self._hf, "get_vocab_size"):
                return int(self._hf.get_vocab_size())
            return int(len(self._hf))
        return len(self._tokens)

    def add_tokens(self, tokens: Iterable[str | bytes]) -> int:
        """Append new tokens (if absent) and return number of added tokens."""
        if self._hf is not None:
            return int(self._hf.add_tokens([t.decode("utf-8") if isinstance(t, bytes) else t for t in tokens]))
        added = 0
        for tok in tokens:
            raw = tok.encode("utf-8") if isinstance(tok, str) else bytes(tok)
            if raw not in self._bytes_to_id:
                idx = len(self._tokens)
                self._tokens.append(raw)
                self._bytes_to_id[raw] = idx
                if len(raw) > self._max_len:
                    self._max_len = len(raw)
                added += 1
        return added

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if self._hf is not None:
            if hasattr(self._hf, "get_vocab_size") and not hasattr(self._hf, "apply_chat_template"):
                ids = list(self._hf.encode(text).ids)
            else:
                ids = list(self._hf.encode(text, add_special_tokens=False))
            if add_bos and self.bos_token_id is not None:
                ids.insert(0, int(self.bos_token_id))
            if add_eos and self.eos_token_id is not None:
                ids.append(int(self.eos_token_id))
            return ids

        data = text.encode("utf-8")
        out: list[int] = [self.bos_token_id] if add_bos else []
        pos = 0
        n = len(data)
        while pos < n:
            matched_id = None
            matched_len = 1
            if self._max_len > 1:
                upper = min(self._max_len, n - pos)
                for width in range(upper, 1, -1):
                    cand = data[pos : pos + width]
                    hit = self._bytes_to_id.get(cand)
                    if hit is not None:
                        matched_id = hit
                        matched_len = width
                        break
            if matched_id is None:
                matched_id = self._bytes_to_id[data[pos : pos + 1]]
            out.append(matched_id)
            pos += matched_len
        if add_eos:
            out.append(self.eos_token_id)
        return out

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        id_list = [int(i) for i in ids]
        if self._hf is not None:
            return str(self._hf.decode(id_list, skip_special_tokens=skip_special_tokens))
        skip = set(self._special.values()) if skip_special_tokens else set()
        buf = bytearray()
        for idx in id_list:
            if idx in skip or not 0 <= idx < len(self._tokens):
                continue
            buf.extend(self._tokens[idx])
        return buf.decode("utf-8", errors="replace")

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        *,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        style: str = "chatml",
    ) -> str | list[int]:
        if self._hf is not None and hasattr(self._hf, "apply_chat_template"):
            rendered = self._hf.apply_chat_template(
                list(messages), add_generation_prompt=add_generation_prompt, tokenize=tokenize,
            )
            return rendered
        if style == "shrf":
            parts = [f"<{m['role']}>\n{m['content']}\n</{m['role']}>\n" for m in messages]
            if add_generation_prompt:
                parts.append("<assistant>\n")
        else:
            # Standard ChatML / LFM-compatible format
            parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
        text = "".join(parts)
        return self.encode(text) if tokenize else text

    def save_pretrained(self, save_directory: str | Path) -> Path:
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        if self._hf is not None and hasattr(self._hf, "save_pretrained"):
            self._hf.save_pretrained(str(out))
            return out
        if self._hf is not None and hasattr(self._hf, "save"):
            self._hf.save(str(out / "tokenizer.json"))
            return out
        payload = {
            "format": "shrf-universal-tokenizer-1",
            "tokens": [list(raw) for raw in self._tokens],
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
        }
        (out / "shrf_tokenizer.json").write_text(json.dumps(payload), encoding="utf-8")
        return out

    @classmethod
    def from_pretrained(cls, source: str | Path, **kwargs) -> UniversalTokenizer:
        path = Path(source)
        shrf_tok = path / "shrf_tokenizer.json"
        if shrf_tok.is_file():
            payload = json.loads(shrf_tok.read_text(encoding="utf-8"))
            tokens = [bytes(b) for b in payload["tokens"]]
            inst = cls(tokens)
            inst.bos_token_id = int(payload["bos_token_id"])
            inst.eos_token_id = int(payload["eos_token_id"])
            inst.pad_token_id = int(payload["pad_token_id"])
            return inst

        try:
            from transformers import AutoTokenizer

            return cls(backend=AutoTokenizer.from_pretrained(str(source), **kwargs))
        except ImportError:
            pass

        tok_json = path / "tokenizer.json"
        if tok_json.is_file():
            try:
                from tokenizers import Tokenizer

                return cls(backend=Tokenizer.from_file(str(tok_json)))
            except ImportError:
                tok_cfg = path / "tokenizer_config.json"
                return cls(backend=_ByteLevelBPEBackend(tok_json, tok_cfg if tok_cfg.is_file() else None))
        raise FileNotFoundError(f"No compatible tokenizer found at {source!r}")
