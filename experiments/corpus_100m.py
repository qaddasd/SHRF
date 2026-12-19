"""Build a reproducible tokenized mixture for the SHRF 100M decoder."""

import argparse
import ast
import gzip
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from .code_checks import CASES, code_prompt
from .curriculum import numeric_equal, problem_key
from .curriculum_data import json_rows, openassistant_examples
from .fable import atomic_write
from .reasoning import encode
from .reasoning_data import ReasoningCase, school_cases, tensorov_cases, verified_cases
from .reasoning_tokenizer import END, FINAL, ReasoningTokenizer

SOURCE_WEIGHTS = {
    "gsm8k": 5, "numina": 4, "tensorov": 4, "verified": 3,
    "oasst-en": 2, "oasst-ru": 2, "mbpp": 1, "sciq": 1, "gsm8k-direct": 6, "teacher-math": 12,
    "original-math": 5, "original-text": 2, "openmath": 5, "morethought": 2, "chartqa": 8,
}
DIRECT_SUFFIX = " Reply with only the number."
CODE_PREFIX = "Write a Python function. "
CODE_SUFFIX = " Return only Python code."
SERVICE_MARKUP = re.compile(r"</?(?:think(?:ing|io)?|tool(?:_call|_response)?|final|assistant|user)\b|<\|",
                            re.IGNORECASE)

ORIGINAL_TEXT = (
    ("en", "Rewrite politely: Send the draft by Friday.",
     "Could you please send me the draft by Friday?"),
    ("en", "Tell a colleague in two sentences that a report is ready and invite corrections.",
     "The report is ready for review. Please let me know if you spot anything that needs correcting."),
    ("en", "Summarize without adding facts: The library closes at six today. It opens at nine tomorrow.",
     "The library closes at 6 today and reopens at 9 tomorrow."),
    ("en", "Provide a short reminder that the meeting moved from Tuesday to Thursday.",
     "A quick reminder that the meeting has moved from Tuesday to Thursday."),
    ("ru", "Перепиши вежливо: Пришли отчёт до пятницы.",
     "Пожалуйста, пришлите отчёт до пятницы."),
    ("ru", "Сообщи коллеге двумя предложениями, что таблица готова. Попроси проверить суммы.",
     "Таблица готова. Пожалуйста, проверь суммы."),
    ("ru", "Кратко перескажи: Выставка откроется в субботу. Вход бесплатный.",
     "Бесплатная выставка откроется в субботу."),
    ("ru", "Напомни коротко, что занятие перенесли с утра на вечер.",
     "Напоминаю, что занятие перенесли с утра на вечер."),
)


def original_math():
    for blocks in range(2, 32):
        for length in range(2, 26):
            for taken in range(1, min(length, 8)):
                total = blocks * length
                prompts = (
                    f"A shelf has {blocks} rows of {length} books. {taken} books are borrowed. How many remain?",
                    f"На полке {blocks} рядов по {length} книг. Взяли {taken} книг. Сколько осталось?",
                )
                for prompt in prompts:
                    yield ReasoningCase("math", prompt, str(total-taken),
                                        f"{blocks} × {length} = {total}. {total} − {taken} = {total-taken}.",
                                        "original-math")


def morethought_text(path):
    """Use standalone text-only exchanges without training on tool transcripts."""
    for row in records(path):
        messages = row.get("messages")
        if not isinstance(messages, list):
            continue
        turns = [message for message in messages if isinstance(message, dict)
                 and message.get("role") not in {"system", "developer"}]
        if len(turns) < 2 or turns[0].get("role") != "user" or turns[1].get("role") != "assistant":
            continue
        user, assistant = turns[:2]
        if assistant.get("tool_calls") or assistant.get("function_call"):
            continue
        prompt, answer = user.get("content"), assistant.get("content")
        if isinstance(prompt, str) and isinstance(answer, str):
            if not SERVICE_MARKUP.search(prompt) and not SERVICE_MARKUP.search(answer):
                yield ReasoningCase("en", prompt.strip(), answer.strip(), source="MoreThought")



def records(path, limit=None):
    if path.suffix != ".parquet":
        source = json_rows(path)
    else:
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        source = (row for batch in parquet.iter_batches(batch_size=512) for row in batch.to_pylist())
    for index, row in enumerate(source):
        if limit is not None and index >= limit:
            break
        yield row


def gsm8k(path):
    for row in records(path):
        rationale, separator, answer = row["answer"].rpartition("####")
        answer = answer.strip().replace(",", "")
        if separator and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", answer):
            rationale = re.sub(r"<<[^>]*>>", "", rationale).strip()
            yield ReasoningCase("math", row["question"].strip(), answer, rationale, "gsm8k")


def openmath_cases(path, limit):
    for row in records(path, limit=limit):
        prompt = (row.get("problem") or "").strip()
        work = (row.get("generated_solution") or "").strip()
        answer = (row.get("expected_answer") or "").strip()
        if prompt and work and answer:
            yield ReasoningCase("math", prompt, answer, work, "nvidia/OpenMathInstruct-2")


def mbpp_prompt(row):
    return CODE_PREFIX + row["text"].strip() + CODE_SUFFIX


def reserved_prompt_key(prompt):
    return problem_key(prompt.removeprefix(CODE_PREFIX).removesuffix(CODE_SUFFIX))


def mbpp_cases(path):
    for row in records(path):
        if 601 <= row["task_id"] <= 974:
            code = row["code"].strip()
            try:
                ast.parse(code)
            except SyntaxError:
                continue
            yield ReasoningCase("code", mbpp_prompt(row), code, source="MBPP")


def split_bucket(key, seed):
    hashed = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(hashed, "big") % 100


def capped_verified(seed):
    for case in school_cases(seed):
        yield case
    yield from verified_cases(seed, 1400)


def raw_sources(args):
    yield "gsm8k", gsm8k(args.gsm_train)
    if args.openmath:
        yield "openmath", openmath_cases(args.openmath, args.openmath_limit)
    if args.morethought:
        yield "morethought", morethought_text(args.morethought)
    if args.original:
        yield "original-math", original_math()
        yield "original-text", (ReasoningCase(language, prompt, answer, source="original-text")
                                for language, prompt, answer in ORIGINAL_TEXT)
    if args.teacher_math:
        yield "teacher-math", (
            ReasoningCase("math", row["prompt"], row["answer"], row["work"], row["teacher"])
            for row in records(args.teacher_math)
            if row.get("verification") in {"gsm8k-final-answer", "numeric-final-answer"}
        )
    if args.numina:
        yield "numina", (ReasoningCase("math", row["problem"].strip(), row["solution"].strip(),
                                      source="project-numina/NuminaMath-CoT")
                         for row in records(args.numina, limit=40000))
    yield "tensorov", tensorov_cases(args.tensorov, args.seed, limit=16000, per_domain=7000,
                                    scan_batches=150)
    dialogues = defaultdict(list)
    for row in openassistant_examples(args.oasst):
        language = row.domain.removeprefix("writing_")
        dialogues[language].append(ReasoningCase(language, row.prompt, row.answer, source=row.source))
    for language in ("en", "ru"):
        yield f"oasst-{language}", dialogues[language]
    if args.mbpp:
        yield "mbpp", mbpp_cases(args.mbpp)
    if args.sciq:
        yield "sciq", (ReasoningCase("en", row["question"].strip(),
                                   (row.get("correct_answer") or row["answer"]).strip(),
                                   source="SciQ") for row in records(args.sciq))
    yield "verified", capped_verified(args.seed)


def prepare(args):
    official = {problem_key(case.prompt): case for case in gsm8k(args.gsm_test)}
    if not official:
        raise ValueError("The GSM8K test input contains no usable examples")
    train, validation = defaultdict(list), defaultdict(list)
    validation["gsm8k-test"].extend(official.values())
    seen = set(official)
    seen.update(reserved_prompt_key(code_prompt(signature, instruction)) for signature, instruction, *_ in CASES)
    if getattr(args, "mbpp_test", None):
        seen.update(reserved_prompt_key(row["text"]) for row in records(args.mbpp_test))
    teacher_seen = set()
    source_counts, math_references = defaultdict(int), {}
    rng = random.Random(args.seed)
    for source, rows in raw_sources(args):
        for case in rows:
            source_counts[source] += 1
            if (not case.prompt or not case.answer or len(case.prompt) > 850
                    or len(case.work)+len(case.answer) > 4000
                    or SERVICE_MARKUP.search(case.prompt)
                    or SERVICE_MARKUP.search(case.work+case.answer)):
                continue
            key = reserved_prompt_key(case.prompt)
            if source == "teacher-math":
                reference = math_references.get(key)
                if (reference is not None and key not in teacher_seen
                        and numeric_equal(case.answer, reference)):
                    train[source].append(case)
                    teacher_seen.add(key)
                continue
            if key in seen:
                continue
            seen.add(key)
            # Keep Russian and English renderings of the same arithmetic tuple together.
            split_key = case.work if source == "original-math" else key
            bucket = split_bucket(split_key, args.seed)
            (validation if bucket < 5 else train)[source].append(case)
            if bucket >= 5 and source in {"gsm8k", "openmath", "original-math"}:
                math_references[key] = case.answer
    if args.vocabulary_from:
        with gzip.open(args.vocabulary_from, "rt", encoding="utf-8") as stream:
            tokenizer = ReasoningTokenizer(json.load(stream)["words"])
    else:
        tokenizer = ReasoningTokenizer.fit(
            (text for cases in train.values() for case in cases
             for text in (case.prompt, case.work, case.answer)), args.vocab_size,
        )

    max_val_examples = getattr(args, "max_val_examples", None)
    if max_val_examples is not None and max_val_examples < 0:
        raise ValueError("max_val_examples must be nonnegative (0 = uncapped)")

    def tokenize(groups, *, evaluation):
        result = {}
        for source, cases in groups.items():
            rng.shuffle(cases)
            encoded = []
            cap = None
            if evaluation:
                if max_val_examples is not None:
                    cap = None if max_val_examples == 0 else max_val_examples
                elif not source.endswith("-test"):
                    cap = 32
            for case in cases:
                row = encode(case, tokenizer, args.context, allow_prefix=False)
                if row is not None:
                    if not evaluation and source == "gsm8k":
                        _, labels, weights = row
                        for index in range(labels.index(FINAL)+1, labels.index(END)):
                            weights[index] = args.gsm_answer_weight
                    encoded.append(row)
                if cap is not None and len(encoded) >= cap:
                    break
            if encoded:
                result[source] = encoded
        return result

    if args.direct_math:
        def direct_rows(cases):
            for case in cases:
                direct = ReasoningCase(case.domain, case.prompt + DIRECT_SUFFIX, case.answer,
                                       source=case.source)
                row = encode(direct, tokenizer, args.context)
                if row is not None:
                    yield row

        # Build direct examples from raw cases before tokenization shuffles or filters GSM8K.
        direct_training = list(direct_rows(train.get("gsm8k", ())))
        ordered_test = sorted(official.values(), key=lambda case: (split_bucket(case.prompt, args.seed),
                                                                   case.prompt))
        direct_heldout = list(direct_rows(ordered_test))[:128]
    training = tokenize(train, evaluation=False)
    heldout = tokenize(validation, evaluation=True)
    if args.direct_math:
        training["gsm8k-direct"] = direct_training
        heldout["gsm8k-direct-test"] = direct_heldout
    if args.chart_train is not None:
        def chart_rows(path, reserved, *, teaching):
            encoded = []
            for row in json_rows(path):
                if row["image_id"] in reserved:
                    continue
                prompts = [(" Give a short answer.", "")]
                if teaching and row.get("work"):
                    prompts.append((" Explain briefly.", row["work"]))
                for suffix, work in prompts:
                    case = ReasoningCase("vision", row["prompt"]+suffix, row["answer"], work)
                    sample = encode(case, tokenizer, args.context)
                    if sample is not None:
                        encoded.append([*sample, row["image"]])
            return encoded

        chart_test = {row["image_id"] for row in json_rows(args.chart_test)}
        chart_validation = getattr(args, "chart_validation", None)
        reserved = chart_test.copy()
        if chart_validation:
            reserved.update(row["image_id"] for row in json_rows(chart_validation))
        training["chartqa"] = chart_rows(args.chart_train, reserved, teaching=True)
        heldout["chartqa"] = chart_rows(chart_validation or args.chart_test,
                                        chart_test if chart_validation else set(), teaching=False)
        if not training["chartqa"] or not heldout["chartqa"]:
            raise ValueError("No disjoint ChartQA train or test examples fit the student context")
    if args.teacher_math and not training.get("teacher-math"):
        raise ValueError("No verified teacher demonstrations fit the training context")
    if not {"gsm8k", "tensorov", "oasst-en", "oasst-ru"} <= training.keys() or not heldout.get("gsm8k-test"):
        raise ValueError("The requested context must fit training sources and the GSM8K test set")
    if args.direct_math:
        if not training["gsm8k-direct"] or not heldout["gsm8k-direct-test"]:
            raise ValueError("No direct GSM8K examples fit the requested context")
    provenance = {}
    for argument in ("gsm_train", "gsm_test", "tensorov", "oasst", "numina", "mbpp", "mbpp_test", "sciq",
                     "teacher_math", "openmath", "morethought", "chart_train", "chart_test", "chart_validation"):
        path = getattr(args, argument, None)
        if path is not None:
            with path.open("rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024*1024), b""):
                    digest.update(chunk)
            provenance[argument] = {"name": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}
            if path.suffix == ".parquet":
                import pyarrow.parquet as pq

                provenance[argument]["input_rows"] = pq.ParquetFile(path).metadata.num_rows
    metadata = {
        "format": "shrf-100m-corpus-1", "context": args.context, "seed": args.seed,
        "sources": provenance, "vocab_size": len(tokenizer.bytes),
        "gsm_answer_weight": args.gsm_answer_weight,
        "imported_counts": dict(source_counts),
        "filtered_train_counts": {source: len(rows) for source, rows in train.items()},
        "train_counts": {source: len(rows) for source, rows in training.items()},
        "validation_counts": {source: len(rows) for source, rows in heldout.items()},
        "train_supervised_tokens": sum(sum(weight > 0 for weight in weights)
                                       for rows in training.values() for _, _, weights, *_ in rows),
    }
    if args.chart_train is not None:
        metadata["chartqa_has_validation"] = bool(chart_validation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(args.output) as path, gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump({"metadata": metadata, "words": tokenizer.words, "train": training, "validation": heldout},
                  stream, separators=(",", ":"))
    print(json.dumps(metadata, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tensorov", "oasst", "gsm-train", "gsm-test", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("numina", "mbpp", "mbpp-test", "sciq", "teacher-math", "openmath", "morethought",
                 "chart-train", "chart-test", "chart-validation"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--openmath-limit", type=int, default=40000)
    parser.add_argument("--original", action="store_true", help="Include original bilingual examples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--vocabulary-from", type=Path, help="Reuse the vocabulary of a previous corpus")
    parser.add_argument("--gsm-answer-weight", type=float, default=1.)
    parser.add_argument("--max-val-examples", type=int, default=None,
                        help="Optional cap on validation examples per split (0 = uncapped; default keeps official *-test splits uncapped and caps internal splits at 32)")
    parser.add_argument("--direct-math", action="store_true",
                        help="Add a separately prompted GSM8K answer-only training pool and test subset")
    args = parser.parse_args()
    if min(args.context, args.openmath_limit) < 1 or not 0 < args.gsm_answer_weight <= 20:
        parser.error("Context must be positive and GSM answer weight must be in (0, 20]")
    if args.max_val_examples is not None and args.max_val_examples < 0:
        parser.error("--max-val-examples must be nonnegative")
    if (args.chart_train is None) != (args.chart_test is None):
        parser.error("Pass both --chart-train and --chart-test")
    if args.chart_validation and not args.chart_train:
        parser.error("Pass ChartQA train and test inputs with its validation split")
    prepare(args)


if __name__ == "__main__":
    main()
