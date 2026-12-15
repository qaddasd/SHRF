"""Universal tokenizer adapter supporting byte-level, extensible vocabs, pure-Python BPE, and HF tokenizers."""
from __future__ import annotations

import functools
import json
import re
import sys
import unicodedata
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path

_UNICODE_MAJOR_SUPPORTED = frozenset({"L", "N", "P", "S", "Z", "M"})
_UNICODE_PROP_ALIASES = {
    "Letter": "L",
    "Uppercase_Letter": "Lu",
    "Lowercase_Letter": "Ll",
    "Titlecase_Letter": "Lt",
    "Modifier_Letter": "Lm",
    "Other_Letter": "Lo",
    "Number": "N",
    "Decimal_Number": "Nd",
    "Letter_Number": "Nl",
    "Other_Number": "No",
    "Punctuation": "P",
    "Symbol": "S",
    "Separator": "Z",
    "Mark": "M",
}


@functools.lru_cache(maxsize=1)
def _unicode_category_intervals() -> dict[str, tuple[tuple[int, int], ...]]:
    """Build exact contiguous Unicode code-point intervals for L/N/P/S/Z/M categories."""
    cat = unicodedata.category
    buckets: dict[str, list[int]] = {k: [] for k in _UNICODE_MAJOR_SUPPORTED}
    for cp in range(0, sys.maxunicode + 1):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = cat(chr(cp))
        major = c[0]
        if major in _UNICODE_MAJOR_SUPPORTED:
            buckets[major].append(cp)
            sub = buckets.get(c)
            if sub is None:
                buckets[c] = [cp]
            else:
                sub.append(cp)

    out: dict[str, tuple[tuple[int, int], ...]] = {}
    for key, cps in buckets.items():
        if not cps:
            out[key] = ()
            continue
        ranges: list[tuple[int, int]] = []
        start = prev = cps[0]
        for cp in cps[1:]:
            if cp == prev + 1:
                prev = cp
            else:
                ranges.append((start, prev))
                start = prev = cp
        ranges.append((start, prev))
        out[key] = tuple(ranges)
    return out


def _complement_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return complement of sorted disjoint intervals over valid Unicode scalar values."""
    spans = ((0, 0xD7FF), (0xE000, sys.maxunicode))
    comp: list[tuple[int, int]] = []
    idx = 0
    n = len(intervals)
    for lo, hi in spans:
        cur = lo
        while idx < n and intervals[idx][1] < lo:
            idx += 1
        j = idx
        while j < n and intervals[j][0] <= hi:
            a, b = intervals[j]
            if a > cur:
                comp.append((cur, min(a - 1, hi)))
            cur = max(cur, b + 1)
            if cur > hi:
                break
            j += 1
        if cur <= hi:
            comp.append((cur, hi))
    return comp


def _intervals_to_charclass_body(intervals: Sequence[tuple[int, int]]) -> str:
    """Format code-point intervals as a flat regex character-class body (no outer brackets)."""
    def _esc(cp: int) -> str:
        ch = chr(cp)
        return "\\" + ch if ch in r"\-[]^" else ch

    parts: list[str] = []
    for a, b in intervals:
        if a == b:
            parts.append(_esc(a))
        elif b == a + 1:
            parts.append(_esc(a) + _esc(b))
        else:
            parts.append(_esc(a) + "-" + _esc(b))
    return "".join(parts)


@functools.lru_cache(maxsize=64)
def _unicode_prop_body(prop: str, negated: bool) -> str | None:
    canonical = _UNICODE_PROP_ALIASES.get(prop, prop)
    intervals = _unicode_category_intervals().get(canonical)
    if intervals is None:
        return None
    if negated:
        intervals = tuple(_complement_intervals(intervals))
    return _intervals_to_charclass_body(intervals)


def _translate_hf_regex(pattern: str) -> tuple[str, list[str]]:
    """Character-class-aware translation of Unicode \\p{...}/\\P{...} properties for stdlib `re`."""
    out: list[str] = []
    unknown: list[str] = []
    in_class = False
    class_start = False
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\" and i + 1 < n:
            nxt = pattern[i + 1]
            if nxt in ("p", "P") and i + 2 < n:
                neg = nxt == "P"
                if pattern[i + 2] == "{":
                    end = pattern.find("}", i + 3)
                    if end != -1:
                        prop = pattern[i + 3 : end]
                        body = _unicode_prop_body(prop, negated=(neg if in_class else False))
                        if body is None:
                            unknown.append(pattern[i : end + 1])
                            out.append(pattern[i : end + 1])
                        elif in_class:
                            out.append(body)
                        else:
                            out.append(("[^" if neg else "[") + body + "]")
                        i = end + 1
                        class_start = False
                        continue
                elif pattern[i + 2].isalpha():
                    prop = pattern[i + 2]
                    body = _unicode_prop_body(prop, negated=(neg if in_class else False))
                    if body is None:
                        unknown.append(pattern[i : i + 3])
                        out.append(pattern[i : i + 3])
                    elif in_class:
                        out.append(body)
                    else:
                        out.append(("[^" if neg else "[") + body + "]")
                    i += 3
                    class_start = False
                    continue
            out.append(pattern[i : i + 2])
            i += 2
            class_start = False
            continue
        if not in_class and ch == "[":
            in_class = True
            out.append("[")
            if i + 1 < n and pattern[i + 1] == "^":
                out.append("^")
                i += 2
            else:
                i += 1
            class_start = True
            continue
        if in_class and ch == "]" and not class_start:
            in_class = False
            out.append("]")
            i += 1
            continue
        out.append(ch)
        class_start = False
        i += 1
    return "".join(out), unknown


@functools.lru_cache(maxsize=256)
def _compile_hf_regex_cached(pattern: str) -> tuple[object, str | None]:
    try:
        return re.compile(pattern), None
    except re.error:
        pass
    try:
        import regex as third_party_regex

        return third_party_regex.compile(pattern), None
    except (ImportError, Exception):
        pass

    adapted, unknown = _translate_hf_regex(pattern)
    if unknown:
        msg = (
            f"Unsupported HF pre_tokenizer Unicode property {', '.join(unknown)} in regex {pattern!r} "
            "without the `regex` package; falling back to GPT-2 pretokenization regex."
        )
        return _ByteLevelBPEBackend._SPLIT_RE, msg
    try:
        return re.compile(adapted), None
    except re.error:
        msg = (
            f"Unsupported HF pre_tokenizer regex {pattern!r} without the `regex` package; "
            "falling back to GPT-2 pretokenization regex."
        )
        return _ByteLevelBPEBackend._SPLIT_RE, msg


def _cfg_find_type(cfg: dict | None, target_type: str) -> dict | None:
    if not isinstance(cfg, dict):
        return None
    if cfg.get("type") == target_type:
        return cfg
    for key in ("pretokenizers", "decoders", "normalizers"):
        children = cfg.get(key)
        if isinstance(children, list):
            for child in children:
                hit = _cfg_find_type(child, target_type)
                if hit is not None:
                    return hit
    return None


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
        self._decoder_cfg = data.get("decoder")

        has_bytelevel = (
            _cfg_find_type(self._pretok_cfg, "ByteLevel") is not None
            or _cfg_find_type(self._decoder_cfg, "ByteLevel") is not None
        )
        metaspace_pre = _cfg_find_type(self._pretok_cfg, "Metaspace")
        metaspace_dec = _cfg_find_type(self._decoder_cfg, "Metaspace")
        has_metaspace = metaspace_pre is not None or metaspace_dec is not None
        self._byte_fallback = bool(
            model.get("byte_fallback", False)
            or _cfg_find_type(self._decoder_cfg, "ByteFallback") is not None
        )
        if has_bytelevel:
            self._use_byte_level = True
        elif has_metaspace or self._decoder_cfg is not None:
            self._use_byte_level = False
        elif self._byte_fallback or ("\u2581" in self.vocab and "\u0120" not in self.vocab):
            self._use_byte_level = False
        else:
            self._use_byte_level = True

        ms_cfg = metaspace_dec or metaspace_pre
        if ms_cfg is not None:
            self._metaspace_replacement: str | None = str(ms_cfg.get("replacement", "\u2581"))
            prepend_scheme = ms_cfg.get("prepend_scheme")
            if prepend_scheme is not None:
                self._metaspace_strip_prefix = prepend_scheme in ("always", "first")
            else:
                self._metaspace_strip_prefix = bool(ms_cfg.get("add_prefix_space", True))
        elif not self._use_byte_level and (
            "\u2581" in self.vocab or _cfg_find_type(self._normalizer_cfg, "Prepend") is not None
        ):
            rep_dec = _cfg_find_type(self._decoder_cfg, "Replace")
            if rep_dec is not None and (rep_dec.get("pattern") or {}).get("String") == "\u2581":
                self._metaspace_replacement = "\u2581"
            elif "\u2581" in self.vocab:
                self._metaspace_replacement = "\u2581"
            else:
                self._metaspace_replacement = None
            strip_dec = _cfg_find_type(self._decoder_cfg, "Strip")
            prepend_norm = _cfg_find_type(self._normalizer_cfg, "Prepend")
            self._metaspace_strip_prefix = bool(
                (strip_dec is not None and strip_dec.get("content") == " " and strip_dec.get("start", 0) > 0)
                or (prepend_norm is not None and prepend_norm.get("prepend") == "\u2581")
            )
        else:
            self._metaspace_replacement = None
            self._metaspace_strip_prefix = False

        self.bos_token_id = self._resolve_special(tok_config, "bos_token", ("<|startoftext|>", "<bos>", "<s>"))
        self.eos_token_id = self._resolve_special(tok_config, "eos_token", ("<|im_end|>", "<|endoftext|>", "<eos>", "</s>"))
        self.pad_token_id = self._resolve_special(tok_config, "pad_token", ("<|pad|>", "<pad>"))

    @staticmethod
    def _compile_hf_regex(pattern: str) -> re.Pattern:
        rx, warn_msg = _compile_hf_regex_cached(pattern)
        if warn_msg is not None:
            warnings.warn(warn_msg, RuntimeWarning, stacklevel=2)
        return rx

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
        if ntype == "Replace":
            pat_cfg = cfg.get("pattern") or {}
            content = str(cfg.get("content", ""))
            if "String" in pat_cfg:
                return text.replace(pat_cfg["String"], content)
            if "Regex" in pat_cfg:
                return self._compile_hf_regex(pat_cfg["Regex"]).sub(content, text)
            return text
        if ntype == "Sequence":
            for child in cfg.get("normalizers", ()):
                text = self._apply_normalizer(text, child)
            return text
        return text

    def _apply_pretokenizer(self, text: str, cfg: dict | None) -> list[str]:
        if not text:
            return []
        if not cfg:
            return self._SPLIT_RE.findall(text) if self._use_byte_level else [text]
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
        if ptype == "Metaspace":
            repl = str(cfg.get("replacement", "\u2581"))
            prepend_scheme = cfg.get("prepend_scheme")
            if prepend_scheme is not None:
                add_prefix = prepend_scheme in ("always", "first")
            else:
                add_prefix = bool(cfg.get("add_prefix_space", True))
            split_on_repl = bool(cfg.get("split", True))
            transformed = text.replace(" ", repl)
            if add_prefix and not transformed.startswith(repl):
                transformed = repl + transformed
            if split_on_repl and repl:
                parts: list[str] = []
                start = 0
                rlen = len(repl)
                while start < len(transformed):
                    search_from = start + rlen if transformed.startswith(repl, start) else start
                    idx = transformed.find(repl, search_from)
                    if idx == -1:
                        parts.append(transformed[start:])
                        break
                    if idx > start:
                        parts.append(transformed[start:idx])
                    start = idx
                return [p for p in parts if p]
            return [transformed] if transformed else []
        if ptype == "Split":
            pat_cfg = cfg.get("pattern") or {}
            if "Regex" in pat_cfg:
                rx = self._compile_hf_regex(pat_cfg["Regex"])
            elif "String" in pat_cfg:
                rx = re.compile(re.escape(pat_cfg["String"]))
            else:
                return [text]
            segments: list[tuple[str, bool]] = []
            pos = 0
            for m in rx.finditer(text):
                if m.start() > pos:
                    segments.append((text[pos:m.start()], False))
                if m.end() > m.start():
                    segments.append((m.group(0), True))
                pos = m.end()
            if pos < len(text):
                segments.append((text[pos:], False))
            if cfg.get("invert", False):
                segments = [(seg, not is_match) for seg, is_match in segments]
            behavior = cfg.get("behavior", "Isolated")
            if behavior == "Removed":
                return [seg for seg, is_delim in segments if not is_delim and seg]
            if behavior == "Isolated":
                return [seg for seg, _ in segments if seg]
            if behavior == "MergedWithPrevious":
                out_prev: list[str] = []
                prev_was_delim = False
                for seg, is_delim in segments:
                    if not seg:
                        continue
                    if is_delim and out_prev and not prev_was_delim:
                        out_prev[-1] += seg
                        prev_was_delim = True
                    else:
                        out_prev.append(seg)
                        prev_was_delim = is_delim
                return out_prev
            if behavior == "MergedWithNext":
                out_next: list[str] = []
                pending_merge_next = False
                for seg, is_delim in segments:
                    if not seg:
                        continue
                    if not is_delim:
                        if pending_merge_next and out_next:
                            out_next[-1] += seg
                            pending_merge_next = False
                        else:
                            out_next.append(seg)
                    else:
                        out_next.append(seg)
                        pending_merge_next = True
                return out_next
            if behavior == "Contiguous":
                out_cont: list[str] = []
                prev_delim = False
                for seg, is_delim in segments:
                    if not seg:
                        continue
                    if is_delim and prev_delim and out_cont:
                        out_cont[-1] += seg
                    else:
                        out_cont.append(seg)
                    prev_delim = is_delim
                return out_cont
            return [seg for seg, _ in segments if seg]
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
        return self._SPLIT_RE.findall(text) if self._use_byte_level else [text]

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
            encoded = (
                "".join(self.b2u[b] for b in piece.encode("utf-8"))
                if self._use_byte_level
                else piece
            )
            for bpe_tok in self._bpe(encoded):
                tid = self.vocab.get(bpe_tok)
                if tid is not None:
                    out.append(tid)
                else:
                    for ch in bpe_tok:
                        if ch in self.vocab:
                            out.append(self.vocab[ch])
                        elif self._byte_fallback:
                            for b in ch.encode("utf-8"):
                                btok = f"<0x{b:02X}>"
                                if btok in self.vocab:
                                    out.append(self.vocab[btok])
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        pieces: list[str] = []
        byte_buf = bytearray()
        if self._use_byte_level:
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

        repl = self._metaspace_replacement
        plain_buf: list[str] = []

        def _flush_bytes() -> None:
            if byte_buf:
                plain_buf.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        def _flush_plain() -> None:
            _flush_bytes()
            if plain_buf:
                seg = "".join(plain_buf)
                plain_buf.clear()
                if repl:
                    seg = seg.replace(repl, " ")
                    if self._metaspace_strip_prefix and seg.startswith(" "):
                        seg = seg[1:]
                pieces.append(seg)

        for tid in ids:
            if skip_special_tokens and tid in self.special_ids:
                continue
            tok = self.id_to_token.get(int(tid))
            if tok is None:
                continue
            if tok in self.added:
                _flush_plain()
                pieces.append(tok)
            elif len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">"):
                try:
                    byte_buf.append(int(tok[3:5], 16))
                    continue
                except ValueError:
                    pass
                _flush_bytes()
                plain_buf.append(tok)
            else:
                _flush_bytes()
                plain_buf.append(tok)
        _flush_plain()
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
            self.bos_token = bos_token
            self.eos_token = eos_token
            self.pad_token = pad_token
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
            self.bos_token = bos_token
            self.eos_token = eos_token
            self.pad_token = pad_token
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
        out: list[int] = [int(self.bos_token_id)] if (add_bos and self.bos_token_id is not None) else []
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
        if add_eos and self.eos_token_id is not None:
            out.append(int(self.eos_token_id))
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
        special_tokens: dict[str, str] = {}
        for attr_name, tid in (
            ("bos_token", self.bos_token_id),
            ("eos_token", self.eos_token_id),
            ("pad_token", self.pad_token_id),
        ):
            if tid is not None and 0 <= tid < len(self._tokens):
                special_tokens[attr_name] = self._tokens[tid].decode("utf-8", errors="replace")
            else:
                val = getattr(self, attr_name, None)
                if isinstance(val, str):
                    special_tokens[attr_name] = val
        payload = {
            "format": "shrf-universal-tokenizer-1",
            "mode": self.mode,
            "tokens": [list(raw) for raw in self._tokens],
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "special_tokens": special_tokens,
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
            bos_id = None if payload.get("bos_token_id") is None else int(payload["bos_token_id"])
            eos_id = None if payload.get("eos_token_id") is None else int(payload["eos_token_id"])
            pad_id = None if payload.get("pad_token_id") is None else int(payload["pad_token_id"])
            saved_specials = payload.get("special_tokens")
            inst = cls.__new__(cls)
            inst._hf = None
            inst.mode = str(payload.get("mode", "vocab"))
            inst._tokens = tokens
            inst._str_to_id = {}
            inst._special = {}
            inst.bos_token_id = bos_id
            inst.eos_token_id = eos_id
            inst.pad_token_id = pad_id
            inst.bos_token = "<bos>"
            inst.eos_token = "<eos>"
            inst.pad_token = "<pad>"
            if isinstance(saved_specials, dict):
                for attr_name, tid in (
                    ("bos_token", bos_id),
                    ("eos_token", eos_id),
                    ("pad_token", pad_id),
                ):
                    tok_str = saved_specials.get(attr_name)
                    if isinstance(tok_str, str):
                        setattr(inst, attr_name, tok_str)
                        if tid is not None:
                            inst._special[tok_str] = tid
                for k, v in saved_specials.items():
                    if k not in ("bos_token", "eos_token", "pad_token") and isinstance(v, int):
                        inst._special[k] = int(v)
            else:
                for attr_name, tid in (
                    ("bos_token", bos_id),
                    ("eos_token", eos_id),
                    ("pad_token", pad_id),
                ):
                    if tid is not None and 0 <= tid < len(tokens):
                        tok_str = tokens[tid].decode("utf-8", errors="replace")
                        setattr(inst, attr_name, tok_str)
                        inst._special[tok_str] = tid
            inst._build_index()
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
