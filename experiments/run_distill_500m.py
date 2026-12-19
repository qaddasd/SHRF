"""Run the SHRF 500M recipe on a remote GPU host with a teacher endpoint."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from .distill_teacher import probe_endpoint, validate_endpoint
from .fable import atomic_write
from .train_100m import has_training_checkpoint


def run(module, *parts):
    command = [sys.executable, "-u", "-m", f"experiments.{module}", *map(str, parts)]
    print(f"Starting {module}", flush=True)
    subprocess.run(command, check=True)


def needs_preparation(args):
    return args.stage == "prepare" or (
        args.stage == "all" and not has_training_checkpoint(args.output)
        and not all((args.output/name).is_file() for name in ("corpus.json.gz", "run.json"))
    )


def launch(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    corpus = output / "corpus.json.gz"
    resume = has_training_checkpoint(output)
    parent_model = args.parent / "model.pt"
    parent_corpus = args.parent / "corpus.json.gz"
    required = {
        "gsm_train": args.data / "gsm-train.parquet",
        "gsm_test": args.data / "gsm-test.parquet",
        "tensorov": args.data / "sft_core_train.parquet",
        "oasst": args.data / "oasst-train.parquet",
        "openmath": args.data / "openmath.parquet",
        "mbpp": args.data / "mbpp-train.parquet",
        "mbpp_test": args.data / "mbpp-test.parquet",
    }
    required.update({key: args.data / filename for key, filename in (
        ("chart_validation", "chart-val.parquet"), ("chart_test", "chart-test.parquet"),
    ) if args.vision})
    train_charts = sorted(args.data.glob("chart-train-*.parquet")) or [args.data / "chart-train.parquet"]
    if args.smoke:
        train_charts = train_charts[:1]
    charts_test = output / "chart-test.jsonl"
    visual_teacher = args.vision and not args.text_teacher
    run_settings = output / "run.json"
    teacher = {"model": args.teacher_model, "revision": args.teacher_revision, "visual": visual_teacher}
    initializer = ["--resume"] if resume else ["--parent", parent_model, "--widen-ffn"]
    if args.stage == "prepare" and resume:
        raise ValueError("Use a separate directory when preparing inputs for a different run")
    if args.stage != "prepare":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for student training and evaluation")
        free, total = torch.cuda.mem_get_info()
        print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda,
                          "gpu": torch.cuda.get_device_name(), "vram_bytes": total, "free_vram_bytes": free,
                          "free_disk_bytes": shutil.disk_usage(output).free}), flush=True)
    if needs_preparation(args):
        for path in (parent_model, parent_corpus, *required.values(), *(train_charts if args.vision else [])):
            if not path.is_file():
                raise FileNotFoundError(path)
        probe_endpoint(args.teacher_url, args.teacher_model, args.teacher_revision,
                       vision=visual_teacher, output=output/"teacher-preflight.json")
        endpoint = ["--base-url", args.teacher_url, "--model", args.teacher_model,
                    "--revision", args.teacher_revision]
        if (args.data/"distill-inputs.json").exists():
            shutil.copyfile(args.data/"distill-inputs.json", output/"distill-inputs.json")
        teacher_math = output / "teacher-math.jsonl"
        math_sources = ([] if args.smoke else ["--openmath", required["openmath"], "--original",
                                               "--openmath-limit", min(2000, args.teacher_limit),
                                               "--original-limit", min(2000, args.teacher_limit)])
        run("distill_teacher", *endpoint, "--gsm-train", required["gsm_train"],
            "--gsm-test", required["gsm_test"], "--cache", output / "teacher.sqlite",
            "--output", teacher_math, "--limit", args.teacher_limit, "--workers", args.workers,
            *math_sources)
        extra = ["--openmath", required["openmath"], "--mbpp", required["mbpp"],
                 "--mbpp-test", required["mbpp_test"]]
        if args.morethought:
            extra.extend(("--morethought", args.morethought))
        if args.vision:
            charts_train = output / "chart-train.jsonl"
            charts_val = output / "chart-val.jsonl"
            run("chartqa", "prepare", "--train", *train_charts, "--test", required["chart_test"],
                "--validation", required["chart_validation"], "--output-validation", charts_val,
                "--images", output / "images", "--output-train", charts_train, "--output-test", charts_test,
                "--train-limit", 64 if args.smoke else 30_000, "--report", output/"chartqa-preparation.json")
            if visual_teacher:
                distilled = output / "chart-distilled.jsonl"
                smoke_limit = ["--max-tokens", 160, "--attempts", 1] if args.smoke else []
                run("chartqa", "distill", *endpoint, "--train", charts_train, "--output", distilled,
                    "--limit", args.chart_limit, "--workers", args.workers, *smoke_limit)
                charts_train = distilled
            extra.extend(("--chart-train", charts_train, "--chart-test", charts_test,
                          "--chart-validation", charts_val))
        run("corpus_100m", "--tensorov", required["tensorov"], "--oasst", required["oasst"],
            "--gsm-train", required["gsm_train"], "--gsm-test", required["gsm_test"],
            "--teacher-math", teacher_math, "--original", "--direct-math", "--gsm-answer-weight", 4,
            "--context", 384, "--vocabulary-from", parent_corpus, "--output", corpus, *extra)
        with atomic_write(run_settings) as path:
            path.write_text(json.dumps({"teacher": teacher, "vision": args.vision, "smoke": args.smoke,
                                        "initialization": "expanded SHRF 100M with transferred weights",
                                        "origin": "verified responses from the configured teacher plus supervised examples",
                                        "parent": str(parent_model)}, indent=2), encoding="utf-8")
    elif not corpus.is_file():
        raise FileNotFoundError(corpus)
    else:
        previous = json.loads(run_settings.read_text(encoding="utf-8"))
        if previous["vision"] != args.vision or previous["smoke"] != args.smoke:
            raise ValueError("Resume with the original --vision and --smoke settings")
        teacher = previous["teacher"]
        visual_teacher = teacher["visual"]

    if args.stage == "prepare":
        return
    vision_flags = ["--vision"] if args.vision else []
    smoke_flags = ["--smoke", "--eval-examples", 1] if args.smoke else ["--eval-examples", 8]
    if args.stage != "evaluate":
        if args.smoke and not resume and args.steps == 2:
            train_steps(args, corpus, initializer, vision_flags, smoke_flags, 1)
            initializer = ["--resume"]
        train_steps(args, corpus, initializer, vision_flags, smoke_flags, args.steps)
    if args.smoke:
        verify_examples(args, output, charts_test)
        return
    if args.stage == "train":
        return

    endpoints = []
    if args.teacher_url:
        if args.teacher_model != teacher["model"] or args.teacher_revision != teacher["revision"]:
            raise ValueError("Use the original distillation model ID and revision for scoring")
        endpoints.extend(("--distillation-teacher", args.teacher_url, teacher["model"], teacher["revision"]))
        if visual_teacher:
            endpoints.append("--visual-teacher")
    if args.reference_url:
        endpoints.extend(("--reference-teacher", args.reference_url, args.reference_model,
                          args.reference_revision))
    run("evaluate_distill", "--gsm-test", required["gsm_test"], "--parent", parent_model,
        "--student", output/"model.pt", "--best", output/"best.pt", "--output", output/"comparison.json",
        *(["--chart-test", charts_test] if args.vision else []), *endpoints)
    verify_examples(args, output, charts_test)


def train_steps(args, corpus, initializer, vision_flags, smoke_flags, steps):
    grad_accum = 2 if args.smoke else int(getattr(args, "grad_accum", 32))
    lr_schedule = str(getattr(args, "lr_schedule", "cosine"))
    raw_warmup = getattr(args, "warmup_steps", None)
    if args.smoke:
        warmup_steps = 0
    elif raw_warmup is not None:
        warmup_steps = int(raw_warmup)
    else:
        total_steps = int(getattr(args, "steps", steps))
        warmup_steps = min(total_steps, max(1, int(0.05 * total_steps)))
    min_lr_scale = float(getattr(args, "min_lr_scale", 0.1))
    run("train_100m", "train", "--corpus", corpus, "--output", args.output, *initializer,
        "--mlp-hidden", 11456 if args.vision else 11464, *vision_flags,
        "--steps", steps, "--microbatch", 1, "--grad-accum", grad_accum,
        "--lr-schedule", lr_schedule, "--warmup-steps", warmup_steps, "--min-lr-scale", min_lr_scale,
        "--save-every", min(250, steps), "--benchmark-external", "--direct-eval", "--device", "cuda",
        *smoke_flags)


def verify_examples(args, output, charts_test):
    from .curriculum_data import json_rows

    examples = [("A drawer holds 13 pencils. You give away five and put in two. Reply with only the number.", "10", [])]
    if args.vision:
        row = list(json_rows(charts_test))[-1]
        examples.append((row["prompt"]+" Give a short answer.", row["answer"], ["--image", row["image"]]))
    results = []
    for prompt, expected, flags in examples:
        command = [sys.executable, "-m", "experiments.train_100m", "generate", "--checkpoint",
                   str(output/"model.pt"), "--prompt", prompt, "--max-tokens", "24", "--device", "cuda", *flags]
        reply = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout.decode("utf-8").strip()
        results.append({"prompt": prompt, "expected": expected, "image": flags[-1] if flags else None,
                        "response": reply})
    with atomic_write(output/"inference-check.json") as path:
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--teacher-url", default=os.environ.get("SHRF_TEACHER_URL"))
    parser.add_argument("--teacher-model", default=os.environ.get("SHRF_TEACHER_MODEL"))
    parser.add_argument("--teacher-revision", default=os.environ.get("SHRF_TEACHER_REVISION"))
    parser.add_argument("--reference-url", default=os.environ.get("SHRF_REFERENCE_URL"))
    parser.add_argument("--reference-model", default=os.environ.get("SHRF_REFERENCE_MODEL"))
    parser.add_argument("--reference-revision", default=os.environ.get("SHRF_REFERENCE_REVISION"))
    parser.add_argument("--morethought", type=Path)
    parser.add_argument("--stage", choices=("all", "prepare", "train", "evaluate"), default="all",
                        help="Release GPU teacher memory between data preparation and student training")
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Use both modalities and reload after step one")
    parser.add_argument("--text-teacher", action="store_true",
                        help="Use ChartQA labels for vision and the teacher for text only")
    for name, default in (("steps", 10000), ("teacher-limit", 7473),
                          ("chart-limit", 20000), ("workers", 4), ("grad-accum", 32)):
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--warmup-steps", type=int, default=None,
                        help="LR warmup steps (default: 5% of total steps, or 0 in --smoke)")
    parser.add_argument("--min-lr-scale", type=float, default=0.1)
    args = parser.parse_args()
    if min(args.steps, args.teacher_limit, args.chart_limit, args.workers, args.grad_accum) < 1:
        parser.error("Steps, worker count, grad-accum and sample limits must be positive")
    if (args.warmup_steps is not None and args.warmup_steps < 0) or not 0.0 <= args.min_lr_scale <= 1.0:
        parser.error("--warmup-steps must be nonnegative and --min-lr-scale in [0, 1]")
    fresh_preparation = needs_preparation(args) and not has_training_checkpoint(args.output)
    if fresh_preparation and not all((args.teacher_url, args.teacher_model, args.teacher_revision)):
        parser.error("A fresh run needs a teacher URL, served model ID and exact revision or weight digest")
    for role, settings in (("distillation", (args.teacher_url, args.teacher_model, args.teacher_revision)),
                           ("reference", (args.reference_url, args.reference_model, args.reference_revision))):
        if any(settings):
            if not all(settings):
                parser.error(f"Supply URL, model ID and revision for the {role} teacher")
            validate_endpoint(parser, SimpleNamespace(base_url=settings[0], limit=1, workers=1,
                                                      max_tokens=24, attempts=1, temperature=0.))
    if args.smoke and args.steps != 2:
        parser.error("The smoke run uses exactly two optimizer updates")
    if args.output.resolve() == args.parent.resolve():
        parser.error("Use a separate output directory for the wider model")
    launch(args)


if __name__ == "__main__":
    main()
