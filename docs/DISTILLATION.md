# SHRF 500M distillation and remote run status

| Run | Observed progress | Persistent resume state |
|---|---|---|
| Vision smoke | Two updates, with a restart between updates and an inference reload | [Recorded smoke metrics](../results/shrf_500m_vision_smoke.json) |
| Colab T4 trial | Update 50 of 10,000 in the last observed log, 400 sampled examples, Colab subsequently disconnected | Update 5 verified on Drive |

The Colab trial expanded SHRF 100M with transferred weights and used
`LiquidAI/LFM3-Omni-2B-GGUF:Q4_K_M` demonstrations. The full evaluation on
GSM8K, ChartQA, and held-out Python tasks remains pending. The smoke run also
records two incorrect answers from the reloaded model.

The target student keeps the same 14 SHRF blocks, width 1,024 and
4,096-token vocabulary as SHRF 100M. Increasing the SwiGLU width from
2,176 to 11,464 adds 399,458,304 parameters across the three projections
in each block. The total is 499,822,964 parameters. The CLI checks the
500,000,000 parameter cap before moving the model to CUDA.

The wider student copies the existing SHRF matrices. New feed-forward
channels get initialized input projections and zero output columns.
At initialization these channels contribute zero to the output. They
receive gradients through the new output columns. This initialization
reuses the SHRF 100M checkpoint and uses a fresh optimizer.

## Teacher and data

Run the teacher and student jobs on a remote machine. The latest requested
teacher is [Liquid AI LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B).
Its [GGUF model card](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF)
documents the OpenAI-compatible server. For a separate teacher experiment
the collector also accepts other endpoint model IDs, such as
[Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B).

~~~bash
llama serve -hf LiquidAI/LFM3-Omni-2B-GGUF:Q4_K_M
~~~

The collector sends only GSM8K training questions and caches responses
in SQLite. It retains complete explanations with a single numeric final
answer matching the dataset. This check verifies the final number. A
correct number can still accompany an incorrect explanation. The student
learns from the text of accepted demonstrations with its own tokenizer.
This setup covers text inputs and text outputs.

~~~bash
python -m experiments.distill_teacher --base-url http://127.0.0.1:8080/v1 --model "$TEACHER_MODEL_ID" \
  --gsm-train data/gsm-train.parquet --gsm-test data/gsm-test.parquet \
  --cache checkpoints/teacher.sqlite --output checkpoints/teacher-math.jsonl --limit 7473
~~~

Set the model ID to the identifier reported by the teacher service. For
an authenticated HTTPS endpoint, put the credential in the
<code>SHRF_TEACHER_API_KEY</code> environment variable. Keep credentials
and private data out of the input files.

Use verified demonstrations alongside the original bilingual arithmetic
and writing examples, [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2),
GSM8K, Tensorov, and OpenAssistant. The OpenMath field contains published
Llama 3.1 405B-generated solutions. Teacher-verified GSM8K variants inherit
the reference question's split and are kept out of validation. The original
English and Russian arithmetic prompts share split assignments by operand tuple.
Exact matching can miss overlapping paraphrases across public datasets.

On the remote host, the following download commands prepare the full
GSM8K split files and one OpenMathInstruct shard.

~~~bash
mkdir -p data
curl -fL https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet -o data/gsm-train.parquet
curl -fL https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet -o data/gsm-test.parquet
curl -fL https://huggingface.co/datasets/nvidia/OpenMathInstruct-2/resolve/main/data/train_1M-00000-of-00003.parquet -o data/openmath.parquet
curl -fL https://huggingface.co/datasets/tensorov/combined-reasoning-distill-cleaned/resolve/main/sft_core_train.parquet -o data/sft_core_train.parquet
curl -fL https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz -o data/2023-04-12_oasst_ready.messages.jsonl.gz
~~~

The optional source <code>--morethought data/morethought.jsonl</code> accepts
the community [Fable-tagged dataset](https://huggingface.co/datasets/MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x).
The importer keeps only standalone text exchanges that fit the student
context. The dataset publisher attributes it to Fable. The source
configuration records which data survived filtering.

~~~bash
python -m pip install -e '.[reasoning]'
python -m experiments.corpus_100m --tensorov data/sft_core_train.parquet \
  --oasst data/2023-04-12_oasst_ready.messages.jsonl.gz \
  --gsm-train data/gsm-train.parquet --gsm-test data/gsm-test.parquet \
  --teacher-math checkpoints/teacher-math.jsonl --original --openmath data/openmath.parquet \
  --vocabulary-from checkpoints/shrf_100m_direct/corpus.json.gz --direct-math \
  --context 384 --output checkpoints/shrf_500m/corpus.json.gz

python -m experiments.train_100m train --corpus checkpoints/shrf_500m/corpus.json.gz \
  --output checkpoints/shrf_500m --parent checkpoints/shrf_100m_direct/model.pt \
  --widen-ffn --mlp-hidden 11464 --steps 10000 --microbatch 1 --accumulate 8 \
  --save-every 250 --direct-eval --gsm-generation-examples 64 --device cuda
~~~

These are launch settings, with an upper bound of 80,000 drawn examples
for 10,000 optimizer updates. Sampling can revisit a question. The
FP32 AdamW trainer requires about 8.0 GB for parameters, gradients, and
the two optimizer moment tensors alone. Activations, transient copies, and
the CUDA runtime add to that amount. A remote student run requires
separate GPU capacity from the teacher or a staged workflow.

Measure the prior SHRF checkpoint, wider student, teacher, and
[LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) on the same
held-out questions. Compare exact numeric accuracy for GSM8K and report
prompt format and generation budget alongside each result. The earlier
SHRF 100M pilot completed its GSM8K check at 0/64. Text generation, reasoning
quality, and parity with LFM3 need measurements from the remote run.

## Add vision

The vision variant uses an FFN width of 11,456 and a small convolutional
encoder. A 128 × 128 RGB image produces 64 learned prefix vectors.
The convolutional layers and image positions add 283,840 parameters
to the 499,478,900-parameter text decoder, for 499,762,740 total.
Expect limited performance on charts with fine print at this resolution.

Use the official [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA)
train and test Parquet files. The commands below use the first train shard.
Use Omni-2B for image demonstrations first,
then [VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) if Omni image
inference is unavailable. Its official GGUF is served with
<code>llama serve -hf LiquidAI/LFM3-VL-2B-GGUF:Q4_K_M</code>.
The text-only LFM3-1.7B can supply the math demonstrations. In that
fallback, train the image branch against the original ChartQA answers.

~~~bash
curl -fL https://huggingface.co/datasets/HuggingFaceM4/ChartQA/resolve/main/data/train-00000-of-00003-49492f364babfa44.parquet -o data/chart-train.parquet
curl -fL https://huggingface.co/datasets/HuggingFaceM4/ChartQA/resolve/main/data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet -o data/chart-test.parquet
python -m pip install Pillow
python -m experiments.chartqa prepare --train data/chart-train.parquet --test data/chart-test.parquet \
  --images data/chart-images --output-train data/chart-train.jsonl --output-test data/chart-test.jsonl

python -m experiments.chartqa distill --train data/chart-train.jsonl --output data/chart-distilled.jsonl \
  --base-url http://127.0.0.1:8080/v1 --model "$TEACHER_MODEL_ID" --limit 20000
~~~

Add <code>--chart-train data/chart-distilled.jsonl --chart-test data/chart-test.jsonl</code>
to corpus preparation, or use <code>data/chart-train.jsonl</code> for
supervised image training. Use <code>--vision --mlp-hidden 11456</code>
for the student training command. Report ChartQA generation alongside
GSM8K and compare it separately against the visual teacher.

~~~bash
python -m experiments.train_100m generate --checkpoint checkpoints/shrf_500m_vision/model.pt \
  --image demo-chart.png --prompt "What is the highest value? Give a short answer." --device cuda
~~~

## Remote vision run

Copy the SHRF source tree and the existing `model.pt` and `corpus.json.gz`
from `checkpoints/shrf_100m_direct` to the training host. Run the commands
below from the project root on that host. The downloader pins each
Hugging Face dataset revision on first use and records file digests and
sizes in `data/distill-inputs.json`.

~~~bash
python -m pip install -e '.[reasoning]' Pillow pytest
python -m pytest -q
python -m experiments.fetch_distill_data --data data --vision
~~~

Set `SHRF_TEACHER_URL` to the OpenAI-compatible API root ending in `/v1`,
`SHRF_TEACHER_MODEL` to the exact served alias, and `SHRF_TEACHER_REVISION`
to the model revision or digest. An authenticated server reads
`SHRF_TEACHER_API_KEY` from the environment. For a local server on the
remote machine, use a loopback address. Serve Omni first. If its image
probe fails, try VL. Use `--text-teacher` with LFM3-1.7B when the available
teacher supports only text. In that mode the image branch uses ChartQA
labels. Set `SHRF_REFERENCE_URL`, `SHRF_REFERENCE_MODEL`, and
`SHRF_REFERENCE_REVISION` for the separate LFM3-1.7B comparison. Use
`SHRF_REFERENCE_API_KEY` for that endpoint if needed.

~~~bash
python -m experiments.run_distill_500m --vision --smoke --data data \
  --parent checkpoints/shrf_100m_direct --output checkpoints/shrf_500m_vision_smoke \
  --steps 2 --teacher-limit 8 --chart-limit 6 --workers 2
~~~

The smoke run's teacher preflight verifies an unchanged question with three
different input images. The run collects a small set of checked demonstrations
and forces a text and an image microbatch in each update. It saves after step
one, reloads the optimizer and weights in a fresh process, and saves step two.
`inference-check.json` records the responses after reloading the final
inference checkpoint on a fresh text and a held-out image example.

The checked-in smoke used four training rows and 421 supervised tokens. Both
reloaded inference answers (text and image) were incorrect. It must not be
reported as a trained 500M text or multimodal model.
[Raw smoke metrics](../results/shrf_500m_vision_smoke.json).

Run the full experiment in a separate directory after the smoke check.
Use persistent space for the output and images. Each full-size resume
checkpoint contains roughly 6 GB of FP32 weights and optimizer tensors.
Saving an update with two existing resume files temporarily needs space
for three copies. The inference weights take roughly 1 GB each.

~~~bash
python -m experiments.run_distill_500m --vision --data data \
  --parent checkpoints/shrf_100m_direct --output checkpoints/shrf_500m_vision --steps 10000
~~~

On a single GPU, run this command first with `--stage prepare`. Once
collection and corpus preparation exit successfully, stop GPU teacher
processes and run it again with `--stage train`. For scoring, restore the
teacher endpoints and run the same command with `--stage evaluate`. Use
the same output directory across the three stages. Preparation can also run
on a CPU-only host with access to the teacher endpoint.

Use the same command to resume, with the prepared corpus, run metadata,
and images available at their original paths. The launcher keeps
`training.pt` and `training.previous.pt` and can recover from the latter
when the latest checkpoint is missing, unreadable, or contains invalid model,
optimizer, scheduler, or RNG state. The run directory admits one trainer at
a time. The trainer uses a file copy
on filesystems without hard links. It saves `model.pt` at the final optimizer step
and `best.pt` from the checkpoint with the lowest token-weighted validation
NLL. If the run stops while saving, the trainer reconciles pending and
previous best weights with the best step in the committed training
checkpoint. `metrics.json` records accepted optimizer updates,
sampled and unique rows by source, target tokens, image-prefix tokens
and CUDA memory. Console logs include rate and AMP overflows.

ChartQA train is filtered against canonical RGB hashes from all official
validation and test images. The official validation split selects the
best checkpoint. The official test split is evaluated separately.
`comparison.json` contains the fixed 64 GSM8K and 64 ChartQA questions,
prompts and model predictions. Generation is greedy with token caps of
12 and 24 respectively per model tokenizer. The ChartQA control uses
the same questions without image input. The code report uses six held-out
function tasks with executable test inputs in a restricted interpreter.
This small diagnostic does not represent an MBPP benchmark score.

The math and ChartQA teacher reports include the model ID, revision,
generation settings, acceptance rate and rejection reasons. Each audit
JSONL contains a seeded sample of accepted explanations for independent
step review. Reasoning approval in collection is based on the final
answer. Review the derivations before reporting sample-level quality.

The data manifest records byte-for-byte inputs. Corpus metadata records
imported, filtered and tokenized row counts. Logs distinguish the rows
drawn by the optimizer from the unique rows used. OpenMathInstruct-2 and
MBPP cards list CC BY 4.0, GSM8K lists MIT, OpenAssistant lists Apache
2.0 and ChartQA lists GPL 3.0. Tensorov lists Apache 2.0 for the combined
dataset and separate terms for its upstream sources. Its card lists some
sources with unspecified terms. Keep that provenance in any distribution
review. Optional `--morethought PATH` uses a third-party dataset and
requires a separate terms and source review before inclusion.
