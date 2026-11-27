# SHRF 100M instruction-tuning pilots

**Status:** the three recorded runs (120, 60, and 100 optimizer updates) are
short instruction-tuning pilots, not a pretrained 100M language model. The
parameter count and checkpoint mechanics do not establish general language
quality or reasoning ability.

The decoder has 100,364,660 trainable parameters in 14 SHRF blocks.
Each block uses width 1,024, a SwiGLU hidden width of 2,176, and a causal
three-lag local mixer. The forest in each block has two depth-three trees
with an eight-dimensional key, 48-dimensional values, an eight-feature
residual sketch, and a soft beam of width two. The 4,096-entry vocabulary
uses bilingual words and UTF-8 byte fallback. The output and input share
their embedding matrix.

Training uses FP32 weights and AdamW state, CUDA FP16 autocast, FP32
SHRF moment accumulation, and per-block activation checkpointing. The
inference export stores large weight tensors in FP16. The training
checkpoint keeps optimizer state, sampler state, and the FP32 weights.

## Data and evaluation

The first run uses cached GSM8K subsets, Tensorov SFT Core, English and
Russian OpenAssistant, the MBPP train task IDs, and generated exercises
with checked targets. The second run reads the original GSM8K main Parquet
files, with 7,473 train rows and 1,319 test rows, and adds a small SciQ
sample. The 256-token cap keeps complete examples. Dataset counts in the
report refer to eligible examples after filtering and splitting, with
sampled counts recorded separately.

The third run adds 6,566 answer-only GSM8K prompts alongside 2,849 GSM8K
examples with complete explanations. The answer-only prompts carry the
instruction “Reply with only the number.” The run updates the last four
blocks and final normalization on CPU, totaling 27,477,976 trainable
parameters for this stage. All 100,364,660 parameters are present in the
inference checkpoint.

Exact normalized prompt deduplication reserves known GSM8K test prompts
before training and removes duplicate training prompts across sources.
A deterministic hash selects validation prompts from other pools.
Cross-dataset paraphrases and translated variants can still overlap.
Validation reports teacher-forced supervised-token negative log-likelihood
in nats. The separate GSM8K generation check scores exact numeric outputs
on a small sample from the official test split.
The third run uses 64 official test questions with the answer-only
instruction and a 12-token generation limit for both checkpoint versions.
An audit found zero normalized prompt matches between the 128-question
direct-answer evaluation pool and the training corpus of each of the
three runs. The audit covers exact normalized strings.

Source cards [GSM8K](https://huggingface.co/datasets/openai/gsm8k),
[Tensorov SFT Core](https://huggingface.co/datasets/tensorov/combined-reasoning-distill-cleaned),
[OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1),
[MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp), and
[SciQ](https://huggingface.co/datasets/allenai/sciq).

## Training runs

The first run starts from random weights and updates the entire decoder
for 120 steps. The second continues for 60 steps from the FP16 export of
the first with a fresh optimizer. In the second run, supervised-token
loss on eight GSM8K test answers went from 3.598 to 3.049 nats. Greedy
generation under the original prompt scored 0/8 at both checkpoints.
[Pilot metrics](../results/shrf_100m_pilot.json) and
[GSM8K continuation metrics](../results/shrf_100m_gsm.json).

The third run performs 100 additional optimizer updates on CPU and samples
200 examples, including 45 direct-answer and 47 explanation GSM8K examples.
Direct-answer validation loss on eight reference responses fell from
3.367 to 2.788 nats per supervised token. On the 64-question generation
check, numeric outputs went from 3 to 4 and exact answers stayed at 0.
These weights are another small instruction-tuning pilot. This run provides
no evidence of improved GSM8K problem-solving accuracy.
[Direct-answer metrics](../results/shrf_100m_direct.json).

## Reproduce

Run from the repository root in PowerShell and point the file paths at
your dataset copies. Corpus preparation accepts Parquet or JSONL for GSM8K,
and optionally accepts a NuminaMath-CoT Parquet shard via `--numina`.

~~~powershell
python -m pip install -e ".[reasoning]"

python -m experiments.corpus_100m --tensorov sft_core_train.parquet --oasst 2023-04-12_oasst_ready.messages.jsonl.gz --gsm-train checkpoints/curriculum_sources/gsm_train.jsonl --gsm-test checkpoints/curriculum_sources/gsm_test.jsonl --mbpp checkpoints/curriculum_sources/mbpp.jsonl --output checkpoints/shrf_100m/corpus.json.gz

python -m experiments.train_100m train --corpus checkpoints/shrf_100m/corpus.json.gz --output checkpoints/shrf_100m --steps 120

python -m experiments.corpus_100m --tensorov sft_core_train.parquet --oasst 2023-04-12_oasst_ready.messages.jsonl.gz --gsm-train train-00000-of-00001.parquet --gsm-test test-00000-of-00001.parquet --mbpp checkpoints/curriculum_sources/mbpp.jsonl --sciq checkpoints/curriculum_sources/sciq.jsonl --output checkpoints/shrf_100m_gsm/corpus.json.gz --vocabulary-from checkpoints/shrf_100m/corpus.json.gz --gsm-answer-weight 4

python -m experiments.train_100m train --corpus checkpoints/shrf_100m_gsm/corpus.json.gz --output checkpoints/shrf_100m_gsm --parent checkpoints/shrf_100m/model.pt --steps 60 --lr 0.0002 --seed 43 --eval-examples 8 --gsm-generation-examples 8 --gsm-sampling-weight 12 --save-every 30

python -m experiments.train_100m generate --checkpoint checkpoints/shrf_100m_gsm/model.pt --prompt "Solve 7x + 11 = 74." --max-tokens 48 --device cuda
~~~

For an interrupted run, use the same corpus and training settings with
`--resume` in place of `--parent`. Set `--steps` to the desired total for
that run. The trainer validates `training.pt` and tries `training.previous.pt`
if the newest file is missing or has invalid training state. Only one trainer
can hold the output directory at a time. `model.pt` is self-contained
for generation and can initialize a new run with a compatible vocabulary.
Resuming an already completed `training.pt` repeats evaluation, generation,
`model.pt` export and `metrics.json` generation. Optional training controls
include `--bf16`, `--warmup-steps`, `--lr-schedule cosine` and
`--min-lr-scale`; scheduler state is included in training checkpoints. The
legacy constant-LR and FP16/FP32 behavior remains the default.
New cosine checkpoints retain their original schedule horizon on resume.
Extending the run past that horizon continues at the configured minimum rate.
Generation streams the full prompt through the recurrent state in chunks
using the checkpoint's context setting.

## Direct-answer continuation

Repeat the full-file corpus preparation above with `--direct-math` and
`--output checkpoints/shrf_100m_direct/corpus.json.gz`. The remaining
settings are the same. Train and generate with the following commands.

~~~powershell
python -m experiments.train_100m train --corpus checkpoints/shrf_100m_direct/corpus.json.gz --output checkpoints/shrf_100m_direct --parent checkpoints/shrf_100m_gsm/model.pt --steps 100 --microbatch 2 --accumulate 1 --eval-examples 8 --gsm-generation-examples 64 --direct-eval --train-last-blocks 4 --threads 4 --gsm-sampling-weight 5 --lr 0.00045 --save-every 25 --seed 44 --device cpu

python -m experiments.train_100m generate --checkpoint checkpoints/shrf_100m_direct/model.pt --prompt "A box holds 6 pencils. How many pencils are in 7 boxes? Reply with only the number." --max-tokens 12 --device cpu
~~~
