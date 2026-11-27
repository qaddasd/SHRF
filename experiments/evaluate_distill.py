"""Compare SHRF checkpoints and Liquid endpoints on fixed held-out examples."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from shrf.decoder import SHRFDecoder

from .chartqa import SHORT_SUFFIX, chart_equal, image_data_url
from .code_checks import CASES, check, code_prompt
from .corpus_100m import DIRECT_SUFFIX, gsm8k, split_bucket
from .curriculum import numeric_equal, save_json
from .curriculum_data import json_rows
from .distill_teacher import request_solution, validate_endpoint
from .reasoning import decode_batch
from .reasoning_tokenizer import ReasoningTokenizer
from .train_100m import corpus_digest, image_tensor

GSM_LIMIT = 12
CHART_LIMIT = 24
CODE_LIMIT = 128


def gsm_cases(path, limit):
    official = {row.prompt: row for row in gsm8k(path)}
    cases = sorted(official.values(), key=lambda row: (split_bucket(row.prompt, 42), row.prompt))
    return [{"prompt": row.prompt+DIRECT_SUFFIX, "answer": row.answer} for row in cases[:limit]]


def score(cases, responses, equal):
    rows = [{**case, "prediction": response, "correct": equal(response, case["answer"])}
            for case, response in zip(cases, responses, strict=True)]
    return {"total": len(rows), "correct": sum(row["correct"] for row in rows),
            "accuracy": sum(row["correct"] for row in rows)/len(rows), "rows": rows}


def chart_score(cases, responses):
    rows = [{"prompt": row["prompt"], "answer": row.get("answers") or [row["answer"]],
             "image_id": row["image_id"], "human_or_augmented": row.get("human_or_augmented")} for row in cases]
    return score(rows, responses, lambda reply, references: any(chart_equal(reply, answer) for answer in references))


def evaluate_code(predict):
    prompts = [code_prompt(signature, instruction) for signature, instruction, _, _ in CASES]
    rows = []
    for prompt, prediction, (_, _, inputs, expected) in zip(prompts, predict(prompts), CASES, strict=True):
        syntax, passes = check(prediction, inputs, expected)
        rows.append({"prompt": prompt, "prediction": prediction, "syntax": syntax, "passes": passes})
    return {"suite": "SHRF held-out Python return expressions", "total": len(rows),
            "passes": sum(row["passes"] for row in rows),
            "pass_rate": sum(row["passes"] for row in rows)/len(rows), "rows": rows}


def _resolve_eval_dtype(device, requested):
    if requested == "fp32" or device.type != "cuda":
        return torch.float32
    if requested == "fp16":
        return torch.float16
    if requested == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def student_scores(path, gsm, charts, device, *, check_code, dtype="auto"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    architecture = saved["metadata"]["architecture"]
    tokenizer = ReasoningTokenizer(saved["words"])
    model = SHRFDecoder(**architecture)
    model.load_state_dict(saved.pop("model"), strict=True)
    model.to(device).eval()
    eval_dtype = _resolve_eval_dtype(device, dtype)

    @torch.inference_mode()
    def predict(prompts, limit, images=None, batch_size=8):
        results = []
        for start in range(0, len(prompts), batch_size):
            end = start+batch_size
            pixels = (torch.stack([image_tensor(Path(path)) for path in images[start:end]]).to(device)
                      if images else None)
            with torch.autocast(device.type, dtype=eval_dtype, enabled=eval_dtype != torch.float32):
                responses = decode_batch(model, tokenizer, prompts[start:end], device,
                                         architecture["context"], limit, pixels=pixels)
            results.extend(responses)
        return results

    results = {"checkpoint_sha256": corpus_digest(path), "step": saved["step"],
               "gsm8k": score(gsm, predict([row["prompt"] for row in gsm], GSM_LIMIT), numeric_equal)}
    if check_code:
        results["code"] = evaluate_code(lambda prompts: predict(prompts, CODE_LIMIT))
    if charts and architecture.get("vision"):
        prompts = [row["prompt"] for row in charts]
        results["chartqa"] = chart_score(charts, predict(prompts, CHART_LIMIT,
                                                        [row["image"] for row in charts], batch_size=4))
        results["chartqa_no_image"] = chart_score(charts, predict(prompts, CHART_LIMIT, batch_size=4))
    return results


def teacher_scores(endpoint, gsm, charts, *, check_code=False):
    def predict(rows, max_tokens, *, images=False):
        endpoint.max_tokens = max_tokens
        for row in rows:
            image = image_data_url(Path(row["image"])) if images else None
            reply, reason = request_solution(endpoint, row["prompt"], image_url=image, instruction=None)
            yield reply if reason == "stop" else ""

    results = {"model": endpoint.model, "revision": endpoint.revision,
               "gsm8k": score(gsm, predict(gsm, GSM_LIMIT), numeric_equal)}
    if charts:
        results["chartqa"] = chart_score(charts, predict(charts, CHART_LIMIT, images=True))
    if check_code:
        results["code"] = evaluate_code(lambda prompts: predict([{"prompt": prompt} for prompt in prompts], CODE_LIMIT))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gsm-test", "parent", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("chart-test", "student", "best"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--distillation-teacher", nargs=3, metavar=("URL", "MODEL", "REVISION"))
    parser.add_argument("--reference-teacher", nargs=3, metavar=("URL", "MODEL", "REVISION"))
    parser.add_argument("--visual-teacher", action="store_true")
    parser.add_argument("--distillation-key-env", default="SHRF_TEACHER_API_KEY")
    parser.add_argument("--reference-key-env", default="SHRF_REFERENCE_API_KEY")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    parser.add_argument("--gsm-examples", type=int, default=64)
    parser.add_argument("--chart-examples", type=int, default=64)
    args = parser.parse_args()
    if min(args.gsm_examples, args.chart_examples) < 1:
        parser.error("Evaluation counts must be positive")
    gsm = gsm_cases(args.gsm_test, args.gsm_examples)
    charts = [{**row, "prompt": row["prompt"]+SHORT_SUFFIX} for row in json_rows(args.chart_test)][:args.chart_examples] if args.chart_test else []
    if not gsm or (args.chart_test and not charts):
        parser.error("The requested benchmark files must include usable examples")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    eval_dtype = _resolve_eval_dtype(device, args.dtype)
    dtype_label = ("fp32" if eval_dtype == torch.float32
                   else ("autocast-bf16" if eval_dtype == torch.bfloat16 else "autocast-fp16"))
    report = {"protocol": {"gsm_tokens": GSM_LIMIT, "chart_tokens": CHART_LIMIT, "code_tokens": CODE_LIMIT,
                           "teacher_temperature": 0, "shrf_decoding": "greedy", "gsm_seed": 42,
                           "gsm_test_sha256": corpus_digest(args.gsm_test),
                           "chart_test_sha256": corpus_digest(args.chart_test) if args.chart_test else None,
                           "shrf_dtype": dtype_label},
              "models": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, path in (("parent", args.parent), ("student", args.student), ("best", args.best)):
        if path:
            print(f"Evaluating {name}", flush=True)
            report["models"][name] = student_scores(path, gsm, charts, device, check_code=True, dtype=args.dtype)
            save_json(args.output, report)
    for name, config, key_env, image_test in (
        ("distillation_teacher", args.distillation_teacher, args.distillation_key_env, args.visual_teacher),
        ("lfm3_1_7b", args.reference_teacher, args.reference_key_env, False),
    ):
        if config:
            print(f"Evaluating {name}", flush=True)
            url, model, revision = config
            endpoint = SimpleNamespace(base_url=url, model=model, revision=revision, api_key_env=key_env,
                                       temperature=0., limit=1, workers=1, max_tokens=GSM_LIMIT, attempts=1)
            validate_endpoint(parser, endpoint)
            report["models"][name] = teacher_scores(endpoint, gsm, charts if image_test else [], check_code=True)
            save_json(args.output, report)
    print(json.dumps({name: {task: {key: val for key, val in metrics.items() if key != "rows"}
                            for task, metrics in results.items() if isinstance(metrics, dict)}
                      for name, results in report["models"].items()}), flush=True)


if __name__ == "__main__":
    main()
