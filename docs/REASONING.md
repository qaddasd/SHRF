# Bilingual SHRF reasoning experiment

The decoder reuses the SHRF layers of the 960-step byte model. The new
vocabulary adds frequent English and Russian words and characters to all
256 byte values. Decimal digits keep their original byte IDs. The
tokenizer distinguishes problem text, short solutions, final answers, and
the end of an answer.

Training mixes the Tensorov SFT Core train file with English and Russian
OpenAssistant exchanges and generated examples with verified answers.
Tensorov's Parquet stores ChatML as JSON strings in `messages_json`.
Long Tensorov responses can supply a prefix of the answer. Those examples
omit the end-of-answer target. Generated mathematics and logic cases
can supervise a short solution before the final answer.

Install the optional Parquet dependency with `python -m pip install -e ".[reasoning]"`.
Run from the repository root with the files at the paths in the command.

```console
python -m experiments.reasoning train --parent checkpoints/shrf_distilled/best.pt --tensorov sft_core_train.parquet --oasst 2023-04-12_oasst_ready.messages.jsonl.gz --gsm-test checkpoints/curriculum_sources/gsm_test.jsonl --output checkpoints/shrf_tensorov_reasoning_v2 --steps 360 --context 192 --batch 6 --device cuda
python -m experiments.reasoning generate --checkpoint checkpoints/shrf_tensorov_reasoning_v2/model.pt --prompt "Solve 7x + 11 = 74. Give a number." --show-work
```

The checkpoint includes the vocabulary. Pass it to `--parent` for a new
training stage with the same vocabulary and a fresh optimizer. At
inference, the optional `--arithmetic` flag loads the separate certified
digit model. The evaluation metrics use the learned decoder alone.

## Continue with mathematics

Pass `--gsm-train` to add examples from the GSM8K training split and turn
on the mathematics-focused batch schedule. Eight of every twelve batches
sample arithmetic or mixed mathematics. The other four rehearse English,
Russian, logic, and Python. The arithmetic generator holds out pairs of
operands for each operation before creating their English and Russian
prompts.

```console
python -m experiments.reasoning train --parent checkpoints/shrf_tensorov_reasoning_v2/model.pt --tensorov sft_core_train.parquet --oasst 2023-04-12_oasst_ready.messages.jsonl.gz --gsm-train checkpoints/curriculum_sources/gsm_train.jsonl --gsm-test checkpoints/curriculum_sources/gsm_test.jsonl --output checkpoints/shrf_tensorov_math --steps 300 --eval-every 100 --context 192 --batch 8 --device cuda
```

The optional digit module also understands implicit coefficients, variable
names `x`, `y`, and `n`, and the bilingual instruction to return a number.
It can return exact rational solutions for linear equations. It handles the
equal-box pencil template using multiplication followed by subtraction.

## Bilingual school exercises

Use the Tensorov Math weights as the parent for a new 360-step run.
The 12-batch cycle includes four batches of school exercises, two of mixed
math, two of integer arithmetic, and one each of English, Russian, code and
logic. School exercises cover two-step arithmetic, signed linear equations,
Newton's second law and equal-group word problems. Each family holds out
parameter tuples before rendering either language. This split tests new
numbers in familiar templates.

~~~console
python -m experiments.reasoning train --parent checkpoints/shrf_tensorov_math/model.pt --tensorov sft_core_train.parquet --oasst 2023-04-12_oasst_ready.messages.jsonl.gz --gsm-train checkpoints/curriculum_sources/gsm_train.jsonl --gsm-test checkpoints/curriculum_sources/gsm_test.jsonl --school-math --output checkpoints/shrf_tensorov_school --steps 360 --eval-every 120 --context 192 --batch 8 --lr 0.00045 --device cuda
~~~

The recorded school run began before the padding fix to the core route
balance loss. Training with this revision excludes padded positions from
routing balance, so scores can differ when rerunning it.

## Rehearse logic and code

The school stage improved Python generation and lost five correct answers
on the 18-question logic exam. The replay schedule assigns four batches per
twelve to logic and two to code. It caps the Tensorov probability within a
domain at the fraction of eligible examples there, with a ceiling of 48%.
For logic, four Tensorov examples made up about 0.27% of the eligible pool.

Replay reuses the School evaluation and its schedule was chosen after seeing
the School logic score. Its reported scores are therefore test-selected
development diagnostics, **not independent held-out results**. An independent
claim requires a new exam frozen after model and schedule selection.

~~~console
python -m experiments.reasoning train --parent checkpoints/shrf_tensorov_school/model.pt --tensorov sft_core_train.parquet --oasst 2023-04-12_oasst_ready.messages.jsonl.gz --gsm-train checkpoints/curriculum_sources/gsm_train.jsonl --gsm-test checkpoints/curriculum_sources/gsm_test.jsonl --school-math --logic-replay --output checkpoints/shrf_tensorov_replay --steps 120 --eval-every 60 --context 192 --batch 8 --lr 0.00025 --device cuda
~~~

## Evaluation

The text metric compares reference answer probabilities in bits per UTF-8
byte on the same English and Russian prompts, reused across checkpoints.
The task tests compare generated numeric and logical answers against known
values. The Python test checks functions on three inputs using a restricted
AST interpreter. The generated probes use reserved operand tuples but familiar
exercise families. A GSM8K official-test slice excluded from training by the
documented exact-prompt checks tests open-ended word problems. Repeated reuse
across adaptive Math → School → Replay stages makes these development
diagnostics rather than an untouched final test.

Evaluation batches autoregressive streams of similar prompt lengths and
feeds each remaining prompt token at its original position. The numeric
specialist can solve the four school templates when enabled at inference.

On an Intel Core i5-10400F with two PyTorch CPU threads, 24 school queries
took a mean 9.98 s serially and 4.01 s in batches of 12. Both modes produced
identical decoded text in this run with the Tensorov Math weights and a
40-token limit. These runs overlapped CUDA training on the same host.
[Timings and conditions](../results/tensorov_school.json).

Data [Tensorov SFT Core](https://huggingface.co/datasets/tensorov/combined-reasoning-distill-cleaned),
[OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1),
and [GSM8K](https://huggingface.co/datasets/openai/gsm8k).
