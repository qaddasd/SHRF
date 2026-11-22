"""Prepare ChartQA images and optionally collect verified teacher explanations."""

import argparse
import base64
import hashlib
import io
import json
import re
from collections import Counter
from itertools import chain
from pathlib import Path

from .corpus_100m import records
from .curriculum import parse_numeric_answer
from .curriculum_data import json_rows
from .distill_teacher import (
    add_endpoint_arguments,
    cached_demonstrations,
    check_solution,
    collection_report,
    request_solution,
    validate_endpoint,
)
from .fable import atomic_write


def chart_equal(prediction, expected):
    guess = parse_numeric_answer(prediction.strip().removesuffix("%"))
    target = parse_numeric_answer(expected.strip().removesuffix("%"))
    if guess is not None and target is not None:
        if re.fullmatch(r"(?:19|20)\d{2}", expected.strip()):
            return guess == target
        return abs(guess-target)*20 <= abs(target)
    return " ".join(prediction.casefold().split()) == " ".join(expected.casefold().split())


CHART_INSTRUCTION = ("Read the chart and explain briefly which values support your answer. "
                     "End with one line FINAL: <answer>.")
SHORT_SUFFIX = " Give a short answer."


def rgb_image(source):
    from PIL import Image

    with Image.open(io.BytesIO(source["image"]["bytes"])) as image:
        return image.convert("RGB")


def image_digest(image):
    return hashlib.sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()


def image_data_url(path):
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def import_charts(path, image_dir, limit, reserved):
    rows = []
    seen = set()
    images = set()
    pixel_hashes = {}
    counts = Counter()
    paths = [path] if isinstance(path, Path) else path
    for source in chain.from_iterable(records(part) for part in paths):
        counts["raw"] += 1
        file_hash = hashlib.sha256(source["image"]["bytes"]).digest()
        digest = pixel_hashes.get(file_hash)
        image = None
        if digest is None:
            image = rgb_image(source)
            digest = pixel_hashes[file_hash] = image_digest(image)
        if digest in reserved:
            counts["reserved_image"] += 1
            continue
        images.add(digest)
        prompt = source["query"].strip()
        answers = [str(answer).strip() for answer in source["label"] if str(answer).strip()]
        if not prompt or not answers:
            counts["empty"] += 1
            continue
        key = (digest, " ".join(prompt.casefold().split()))
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        if len(rows) == limit:
            counts["over_limit"] += 1
            continue
        output = image_dir / f"{digest}.png"
        if not output.exists():
            if image is None:
                image = rgb_image(source)
            with atomic_write(output) as temp:
                image.save(temp, format="PNG")
        rows.append({"image": str(output.resolve()), "image_id": digest, "prompt": prompt,
                     "answer": answers[0], "answers": answers,
                     "human_or_augmented": source.get("human_or_machine")})
    counts.update(kept=len(rows), unique_images=len(images))
    return rows, images, dict(counts)


def prepare(args):
    args.images.mkdir(parents=True, exist_ok=True)
    test, reserved, test_counts = import_charts(args.test, args.images, args.test_limit, set())
    train_reserved = reserved.copy()
    splits = [(args.output_test, test)]
    counts = {"test": test_counts}
    if args.validation:
        validation, images, counts["validation"] = import_charts(
            args.validation, args.images, args.test_limit, reserved,
        )
        train_reserved.update(images)
        splits.append((args.output_validation, validation))
    train, _, counts["train"] = import_charts(args.train, args.images, args.train_limit, train_reserved)
    splits.append((args.output_train, train))
    for output, rows in splits:
        if not rows:
            raise ValueError(f"ChartQA has no usable rows for {output.name}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(output) as temp:
            temp.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows), encoding="utf-8")
    print(json.dumps(counts))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(args.report) as temp:
            temp.write_text(json.dumps(counts, indent=2), encoding="utf-8")


def distill(args):
    if args.train.resolve() == args.output.resolve():
        raise ValueError("Use distinct ChartQA input and output files")
    rows = list(json_rows(args.train))
    if not rows:
        raise ValueError("No training chart rows")

    def solve(row):
        content, finish = request_solution(args, row["prompt"], image_url=image_data_url(Path(row["image"])),
                                           instruction=CHART_INSTRUCTION)
        return check_solution(content, finish, row["answer"], chart_equal, max_work=1000)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected = rows[:args.limit]
    results = cached_demonstrations(args, CHART_INSTRUCTION, selected, solve,
                                    extra_key=lambda row: row["image_id"])
    accepted = [{**row, "work": result["work"], "teacher": args.model}
                for row, result in zip(selected, results, strict=True) if result["work"]]
    collection_report(args, CHART_INSTRUCTION, results, accepted)
    if not accepted:
        raise ValueError("No chart explanations matched the references. Review the teacher collection report.")
    by_key = {(row["image_id"], row["prompt"]): row for row in accepted}
    with atomic_write(args.output) as temp, temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(by_key.get((row["image_id"], row["prompt"]), row), ensure_ascii=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--train", required=True, type=Path, nargs="+")
    for name in ("test", "images", "output-train", "output-test"):
        preparation.add_argument("--"+name, required=True, type=Path)
    for name in ("validation", "output-validation", "report"):
        preparation.add_argument("--"+name, type=Path)
    preparation.add_argument("--train-limit", type=int, default=20000)
    preparation.add_argument("--test-limit", type=int, default=512)
    teaching = commands.add_parser("distill")
    for name in ("train", "output"):
        teaching.add_argument("--"+name, required=True, type=Path)
    add_endpoint_arguments(teaching)
    args = parser.parse_args()
    if args.command == "prepare":
        if min(args.train_limit, args.test_limit) < 1:
            parser.error("Both ChartQA limits must be positive")
        if bool(args.validation) != bool(args.output_validation):
            parser.error("Pass both --validation and --output-validation")
        prepare(args)
    else:
        validate_endpoint(parser, args)
        distill(args)


if __name__ == "__main__":
    main()
