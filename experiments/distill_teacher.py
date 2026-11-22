"""Collect answer-checked text demonstrations from an OpenAI-compatible teacher."""

import argparse
import base64
import hashlib
import io
import json
import os
import random
import re
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .corpus_100m import gsm8k, openmath_cases, original_math, split_bucket
from .curriculum import numeric_equal, parse_numeric_answer, problem_key
from .fable import atomic_write

FINAL_LINE = re.compile(r"(?im)^FINAL[ \t]*:[ \t]*(.+)$")
INSTRUCTION = ("Solve the problem in the user's language. Give a concise explanation with the "
               "necessary calculations. End with a separate line FINAL: <number>.")


def accepted_solution(text, expected):
    return check_solution(text, "stop", expected, numeric_equal)[0]


def check_solution(text, finish, expected, equal, *, max_work=1800):
    if finish != "stop":
        return None, "truncated" if finish == "length" else "incomplete"
    if not text.strip():
        return None, "empty"
    matches = list(FINAL_LINE.finditer(text))
    if len(matches) != 1 or text[matches[0].end():].strip():
        return None, "final_format"
    explanation = text[:matches[0].start()].strip()
    if not 8 <= len(explanation) <= max_work:
        return None, "explanation_length"
    if any(marker in explanation.casefold() for marker in ("<think", "</think", "<|", "<final>")):
        return None, "markup"
    if not equal(matches[0][1], expected):
        return None, "wrong_answer"
    return explanation, "accepted"


def request_solution(args, prompt, *, image_url=None, instruction=INSTRUCTION):
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(args.api_key_env)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    content = prompt if image_url is None else [
        {"type": "image_url", "image_url": {"url": image_url}}, {"type": "text", "text": prompt},
    ]
    messages = ([{"role": "system", "content": instruction}] if instruction else [])
    messages.append({"role": "user", "content": content})
    body = {"model": args.model, "messages": messages,
            "temperature": args.temperature, "max_tokens": args.max_tokens}
    request = Request(args.base_url.rstrip("/") + "/chat/completions",
                      data=json.dumps(body).encode(), headers=headers)
    with urlopen(request, timeout=180) as response:
        choice = json.load(response)["choices"][0]
    content = choice["message"].get("content")
    return content if isinstance(content, str) else "", choice.get("finish_reason")


def teacher_settings(args):
    return {"model": args.model, "revision": args.revision, "temperature": args.temperature,
            "max_tokens": args.max_tokens, "attempts": args.attempts, "selection_seed": args.seed}


def probe_endpoint(base_url, model, revision, *, vision, output):
    args = SimpleNamespace(base_url=base_url, model=model, max_tokens=24, temperature=0.,
                           api_key_env="SHRF_TEACHER_API_KEY")
    prompt = "How many items are there if you combine seven items and five items? Reply with only the number."
    response, finish = request_solution(args, prompt, instruction=None)
    trials = [{"prompt": prompt, "expected": "12", "reply": response, "finish_reason": finish,
               "correct": finish == "stop" and numeric_equal(response, "12")}]
    if vision:
        from PIL import Image, ImageDraw

        prompt = "What color is the large square? Reply with only the color."
        for color in ("blue", "red", "green"):
            image = Image.new("RGB", (192, 192), "white")
            ImageDraw.Draw(image).rectangle((28, 28, 164, 164), fill=color)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            data = base64.b64encode(buffer.getvalue()).decode("ascii")
            reply, finish = request_solution(args, prompt, image_url=f"data:image/png;base64,{data}",
                                             instruction=None)
            correct = finish == "stop" and reply.strip().casefold().rstrip(".") == color
            trials.append({"prompt": prompt, "expected": color, "reply": reply, "finish_reason": finish,
                           "correct": correct})
    passed = all(trial["correct"] for trial in trials)
    report = {"model": model, "revision": revision, "vision_requested": vision, "passed": passed,
              "temperature": args.temperature, "max_tokens": args.max_tokens, "trials": trials}
    with atomic_write(output) as path:
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not passed:
        raise ValueError(f"Teacher capability probe failed. Review {output}")

def cached_demonstrations(args, instruction, rows, request, *, extra_key=lambda row: None):
    cache = args.cache or args.output.with_suffix(".sqlite")
    cache.parent.mkdir(parents=True, exist_ok=True)
    scope = hashlib.sha256(json.dumps([args.base_url, teacher_settings(args), instruction]).encode()).hexdigest()
    keys = [hashlib.sha256(json.dumps([row["prompt"], row["answer"], extra_key(row)]).encode()).hexdigest()
            for row in rows]

    def solve(row):
        reasons = []
        for _ in range(args.attempts):
            work, reason = request(row)
            reasons.append(reason)
            if work:
                return {"work": work, "attempts": reasons}
        return {"work": None, "attempts": reasons}

    with closing(sqlite3.connect(cache)) as database:
        database.execute("CREATE TABLE IF NOT EXISTS attempts "
                         "(scope TEXT, key TEXT, payload TEXT, PRIMARY KEY(scope,key))")
        cached = dict(database.execute("SELECT key,payload FROM attempts WHERE scope=?", (scope,)))
        pending = {key: row for key, row in zip(keys, rows, strict=True) if key not in cached}
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            for key, result in zip(pending, workers.map(solve, pending.values()), strict=True):
                payload = json.dumps(result, ensure_ascii=False)
                database.execute("INSERT OR IGNORE INTO attempts VALUES (?,?,?)", (scope, key, payload))
                database.commit()
                cached[key] = payload
    return [json.loads(cached[key]) for key in keys]


def collection_report(args, instruction, results, accepted, **details):
    report = {"teacher": teacher_settings(args), "instruction": instruction, "questions": len(results),
              "accepted": len(accepted), "acceptance_rate": len(accepted)/len(results),
              "attempt_outcomes": dict(Counter(reason for row in results for reason in row["attempts"])),
              "rejection_reasons": dict(Counter(row["attempts"][-1] for row in results if not row["work"])),
              **details}
    print(json.dumps(report), flush=True)
    with atomic_write(args.output.with_suffix(".report.json")) as path:
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    audit = random.Random(args.seed).sample(accepted, min(len(accepted), 30))
    with atomic_write(args.output.with_suffix(".audit.jsonl")) as path:
        path.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in audit), encoding="utf-8")


def collect(args):
    reserved = {problem_key(row.prompt) for row in gsm8k(args.gsm_test)}
    if not reserved:
        raise ValueError("The official test file contains no usable questions")
    groups = [("gsm8k", gsm8k(args.gsm_train), args.limit)]
    if args.openmath:
        groups.append(("openmath", openmath_cases(args.openmath, args.openmath_scan), args.openmath_limit))
    if args.original:
        groups.append(("original-math", original_math(), args.original_limit))
    candidates, counts = [], {}
    for source, cases, limit in groups:
        pool = {}
        raw = 0
        for case in cases:
            raw += 1
            key = problem_key(case.prompt)
            split_key = case.work if source == "original-math" else key
            if (key and key not in reserved and split_bucket(split_key, args.seed) >= 5
                    and len(case.prompt) <= 850 and parse_numeric_answer(case.answer) is not None):
                pool.setdefault(key, {"prompt": case.prompt, "answer": case.answer, "source": source})
        sample = sorted(pool)
        random.Random(args.seed).shuffle(sample)
        candidates.extend(pool[key] for key in sample[:limit])
        counts[source] = {"imported": raw, "eligible": len(pool), "requested": min(len(pool), limit)}
        reserved.update(pool)
    if not candidates:
        raise ValueError("No eligible math training questions")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def solve(row):
        content, finish = request_solution(args, row["prompt"])
        return check_solution(content, finish, row["answer"], numeric_equal)

    results = cached_demonstrations(args, INSTRUCTION, candidates, solve)
    accepted = [{**row, "work": result["work"], "teacher": args.model, "verification": "numeric-final-answer"}
                for row, result in zip(candidates, results, strict=True) if result["work"]]
    for source, info in counts.items():
        info["accepted"] = sum(row["source"] == source for row in accepted)
    collection_report(args, INSTRUCTION, results, accepted, sources=counts)
    if not accepted:
        raise ValueError("The teacher produced no accepted answers. Review the teacher collection report.")
    with atomic_write(args.output) as path:
        path.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in accepted), encoding="utf-8")


def add_endpoint_arguments(parser):
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible API root ending in /v1")
    parser.add_argument("--model", required=True, help="Exact model ID configured on the endpoint")
    parser.add_argument("--api-key-env", default="SHRF_TEACHER_API_KEY")
    parser.add_argument("--revision", default=os.environ.get("SHRF_TEACHER_REVISION"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--temperature", type=float, default=.4)
    for name, default in (("limit", 1000), ("workers", 4), ("max-tokens", 512), ("seed", 42), ("attempts", 2)):
        parser.add_argument("--"+name, type=int, default=default)


def validate_endpoint(parser, args):
    endpoint = urlsplit(args.base_url)
    if ((endpoint.scheme != "https" and (endpoint.scheme != "http"
                                        or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}))
            or not endpoint.hostname or endpoint.username or endpoint.password or endpoint.query
            or endpoint.fragment):
        parser.error("Use HTTPS or a loopback HTTP API root without embedded credentials")
    if min(args.limit, args.workers, args.max_tokens, args.attempts) < 1:
        parser.error("Limit, workers, attempts and token limit must be positive")
    if not 0 <= args.temperature <= 2:
        parser.error("Temperature must be in [0, 2]")
    if getattr(args, "cache", None) and args.cache.resolve() == args.output.resolve():
        parser.error("Use separate paths for the SQLite cache and output")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gsm-train", "gsm-test", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--openmath", type=Path)
    parser.add_argument("--original", action="store_true")
    for name, default in (("openmath-limit", 2000), ("original-limit", 2000), ("openmath-scan", 40000)):
        parser.add_argument("--"+name, type=int, default=default)
    add_endpoint_arguments(parser)
    args = parser.parse_args()
    validate_endpoint(parser, args)
    if min(args.openmath_limit, args.original_limit, args.openmath_scan) < 1:
        parser.error("The additional math bounds must be positive")
    collect(args)


if __name__ == "__main__":
    main()
