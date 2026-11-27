import gzip
import json
from argparse import Namespace

import pytest
import torch
from torch.nn import functional as F

from experiments import run_distill_500m, train_100m
from experiments.fable import IGNORE, atomic_write
from experiments.reasoning import make_batch
from experiments.run_lock import training_lock


class IdentityScaler:
    @staticmethod
    def scale(loss):
        return loss


class ToyDecoder(torch.nn.Module):
    def __init__(self, vocab_size=4, **_):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(vocab_size*vocab_size, dtype=torch.float32).reshape(
            vocab_size, vocab_size) / 100)

    def forward(self, ids, valid_mask=None, checkpoint_blocks=False, pixels=None):
        return self.weight[ids], None, self.weight.sum() * .01


def test_training_directory_lock_rejects_parallel_writer_and_releases(tmp_path):
    with training_lock(tmp_path), pytest.raises(RuntimeError, match="training lock"):
        with training_lock(tmp_path):
            pytest.fail("The same run admitted a second writer")
    with training_lock(tmp_path):
        assert (tmp_path / ".training.lock").is_file()


def weighted_terms(model, rows):
    ids, labels, weights, valid = make_batch(rows, torch.device("cpu"))
    logits, _, aux = model(ids, valid_mask=valid, checkpoint_blocks=True)
    nll = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE, reduction="none")
    return (nll * weights.flatten()).sum(), aux


def test_gradient_accumulation_uses_one_global_weight_denominator():
    batches = [
        [([0, 1], [IGNORE, 1], [0., 4.])],
        [([0, 1, 0], [IGNORE, 0, 1], [0., 1., 2.]),
         ([0, 1, 0], [IGNORE, 1, 0], [0., 1., 2.])],
    ]
    model = ToyDecoder(vocab_size=2)
    reported = train_100m.backward_microbatches(
        model, batches, torch.device("cpu"), False, IdentityScaler(), 10., torch.float16)
    actual = model.weight.grad.clone()
    model.zero_grad(set_to_none=True)

    terms = [weighted_terms(model, batch) for batch in batches]
    expected = sum(numerator for numerator, _ in terms) / 10 + sum(aux for _, aux in terms) / 2
    expected.backward()
    torch.testing.assert_close(model.weight.grad, actual)
    assert reported == pytest.approx(expected.item())


def test_external_selection_excludes_official_chartqa_test():
    corpus = {
        "metadata": {},
        "validation": {"gsm8k-test": [1], "chartqa": [2], "gsm8k": [3]},
    }
    assert train_100m.validation_for_selection(corpus, True) == {"gsm8k": [3]}
    corpus["metadata"]["chartqa_has_validation"] = True
    assert train_100m.validation_for_selection(corpus, True) == {"chartqa": [2], "gsm8k": [3]}
    assert train_100m.validation_for_selection(corpus, False) == corpus["validation"]


def test_optional_precision_and_scheduler_preserve_legacy_defaults():
    cpu = torch.device("cpu")
    legacy = Namespace(fp32=False, bf16=False)
    assert train_100m.precision_settings(legacy, cpu) == (False, torch.float16)
    bf16 = Namespace(fp32=False, bf16=True)
    assert train_100m.precision_settings(bf16, cpu) == (True, torch.bfloat16)
    fp32 = Namespace(fp32=True, bf16=False)
    assert train_100m.precision_settings(fp32, torch.device("cuda")) == (False, torch.float16)

    parameter = torch.nn.Parameter(torch.tensor(1.))
    optimizer = torch.optim.SGD([parameter], lr=1.)
    assert train_100m.make_scheduler(
        Namespace(lr_schedule="constant", warmup_steps=0, min_lr_scale=0., steps=8), optimizer) is None

    args = Namespace(lr_schedule="cosine", warmup_steps=2, min_lr_scale=.1, steps=8)
    scheduler = train_100m.make_scheduler(args, optimizer)
    assert optimizer.param_groups[0]["lr"] == .5
    for _ in range(2):
        optimizer.step()
        scheduler.step()
    expected_optimizer = optimizer.state_dict()
    expected_scheduler = scheduler.state_dict()
    optimizer.step()
    scheduler.step()
    expected_lr = optimizer.param_groups[0]["lr"]

    restored_parameter = torch.nn.Parameter(torch.tensor(1.))
    restored_optimizer = torch.optim.SGD([restored_parameter], lr=1.)
    restored_scheduler = train_100m.make_scheduler(args, restored_optimizer)
    restored_optimizer.load_state_dict(expected_optimizer)
    restored_scheduler.load_state_dict(expected_scheduler)
    restored_optimizer.step()
    restored_scheduler.step()
    assert restored_optimizer.param_groups[0]["lr"] == pytest.approx(expected_lr)


def test_atomic_checkpoint_writers_have_independent_temp_files(tmp_path):
    target = tmp_path / "checkpoint"
    target.write_text("original")
    with atomic_write(target) as first:
        first.write_text("first")
        with pytest.raises(RuntimeError, match="interrupted"):
            with atomic_write(target) as second:
                assert second != first
                second.write_text("partial")
                raise RuntimeError("interrupted")
        assert target.read_text() == "original"
        assert not second.exists()
    assert target.read_text() == "first"


def test_checkpoint_backup_on_filesystem_without_hard_links(tmp_path, monkeypatch):
    latest = tmp_path / "training.pt"
    previous = tmp_path / "training.previous.pt"
    latest.write_bytes(b"current checkpoint")
    previous.write_bytes(b"older checkpoint")

    def unsupported_link(*_):
        raise OSError("hard links unavailable")

    monkeypatch.setattr(train_100m.os, "link", unsupported_link)
    train_100m.copy_training_checkpoint(latest, previous)
    assert previous.read_bytes() == latest.read_bytes()

    def interrupted_copy(_source, destination):
        destination.write_bytes(b"partial checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(train_100m.shutil, "copyfile", interrupted_copy)
    with pytest.raises(OSError, match="disk full"):
        train_100m.copy_training_checkpoint(previous, latest)
    assert latest.read_bytes() == previous.read_bytes() == b"current checkpoint"
    assert not list(tmp_path.glob("*.tmp"))


def test_best_export_reconciles_pending_and_prior_committed_steps(tmp_path):
    destination = tmp_path / "best.pt"
    pending = tmp_path / "best.pending.pt"
    weights = {"probe": torch.tensor([1.0])}
    train_100m.export_weights(destination, weights, {}, [], 2)
    train_100m.export_weights(pending, weights, {}, [], 3)
    train_100m.publish_best_checkpoint(tmp_path, {"best_validation": {"step": 2}})
    assert pending.exists()
    train_100m.publish_best_checkpoint(tmp_path, {"best_validation": {"step": 3}})
    assert not pending.exists()
    assert torch.load(destination, weights_only=True)["step"] == 3
    train_100m.publish_best_checkpoint(tmp_path, {"best_validation": {"step": 2}})
    assert torch.load(destination, weights_only=True)["step"] == 2


def test_final_resume_reexports_reevaluates_and_saves_scheduler(tmp_path, monkeypatch):
    corpus_path = tmp_path / "corpus.json.gz"
    row = [[0, 1, 2], [IGNORE, 1, 2], [0., 1., 2.]]
    corpus = {
        "metadata": {"context": 4, "vocab_size": 4},
        "words": [],
        "train": {"gsm8k": [row]},
        "validation": {"gsm8k-test": [row]},
    }
    with gzip.open(corpus_path, "wt", encoding="utf-8") as stream:
        json.dump(corpus, stream)
    output = tmp_path / "run"
    args = Namespace(
        device="cpu", fp32=True, bf16=False, corpus=corpus_path, output=output,
        resume=False, seed=42, width=4, layers=1, mlp_hidden=4, vision=False,
        train_last_blocks=0, parameter_budget=1000, lr=.01, microbatch=1,
        accumulate=2, lr_schedule="cosine", warmup_steps=1, min_lr_scale=.1,
        steps=1, gsm_sampling_weight=None, benchmark_external=False, eval_examples=1,
        smoke=False, parent=None, widen_ffn=False, gsm_generation_examples=0,
        direct_eval=False, chart_generation_examples=1, save_every=1, log_every=1,
    )
    monkeypatch.setattr(train_100m, "SHRFDecoder", ToyDecoder)
    train_100m.train(args)
    checkpoint = torch.load(output / "training.pt", map_location="cpu", weights_only=True)
    assert checkpoint["scheduler"]["last_epoch"] == 1
    (output / "model.pt").unlink()

    calls = 0

    def evaluated(*evaluate_args):
        nonlocal calls
        calls += 1
        return {"gsm8k-test": {"nll": 1., "target_tokens": 2, "examples": 1}}

    monkeypatch.setattr(train_100m, "evaluate", evaluated)
    resumed = Namespace(**vars(args))
    resumed.resume = True
    train_100m.train(resumed)
    assert calls == 1
    assert (output / "model.pt").is_file()
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["after"]["gsm8k-test"]["nll"] == 1.

    assert checkpoint["scheduler"]["shrf_total_steps"] == 1


@pytest.mark.parametrize("damage", ["missing", "model", "optimizer", "nonfinite"])
def test_resume_recovers_latest_and_retains_original_cosine_horizon(tmp_path, monkeypatch, damage):
    corpus_path = tmp_path / "corpus.json.gz"
    row = [[0, 1, 2], [IGNORE, 1, 2], [0., 1., 2.]]
    corpus = {"metadata": {"context": 4, "vocab_size": 4}, "words": [],
              "train": {"gsm8k": [row]}, "validation": {"gsm8k": [row]}}
    with gzip.open(corpus_path, "wt", encoding="utf-8") as stream:
        json.dump(corpus, stream)
    output = tmp_path / "run"
    args = Namespace(
        device="cpu", fp32=True, bf16=False, corpus=corpus_path, output=output,
        resume=False, seed=42, width=4, layers=1, mlp_hidden=4, vision=False,
        train_last_blocks=0, parameter_budget=1000, lr=.01, microbatch=1,
        accumulate=1, lr_schedule="cosine", warmup_steps=0, min_lr_scale=.1,
        steps=3, gsm_sampling_weight=None, benchmark_external=True, eval_examples=1,
        smoke=False, parent=None, widen_ffn=False, gsm_generation_examples=0,
        direct_eval=True, chart_generation_examples=1, save_every=1, log_every=1,
    )
    monkeypatch.setattr(train_100m, "SHRFDecoder", ToyDecoder)
    train_100m.train(args)
    latest = output / "training.pt"
    backup = output / "training.previous.pt"
    if damage == "missing":
        latest.unlink()
    else:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if damage == "model":
            saved["model"].pop(next(iter(saved["model"])))
        elif damage == "optimizer":
            next(iter(saved["optimizer"]["state"].values()))["exp_avg"] = torch.zeros(100)
        else:
            next(iter(saved["model"].values())).fill_(torch.nan)
        torch.save(saved, latest)
    assert backup.is_file()
    assert not run_distill_500m.needs_preparation(Namespace(stage="all", output=output))

    args.resume, args.steps = True, 5
    train_100m.train(args)
    checkpoint = torch.load(latest, map_location="cpu", weights_only=True)
    assert checkpoint["step"] == 5
    assert checkpoint["scheduler"]["shrf_total_steps"] == 3
    assert checkpoint["optimizer"]["param_groups"][0]["lr"] == pytest.approx(.001)


def test_distill_preparation_can_run_on_cpu_only_host(tmp_path, monkeypatch):
    data, parent, output = (tmp_path / directory for directory in ("data", "parent", "run"))
    parent.mkdir()
    data.mkdir()
    for name in ("model.pt", "corpus.json.gz"):
        (parent / name).touch()
    for name in ("gsm-train", "gsm-test", "sft_core_train", "oasst-train", "openmath", "mbpp-train", "mbpp-test"):
        (data / f"{name}.parquet").touch()
    args = Namespace(data=data, parent=parent, output=output, stage="prepare", vision=False,
                     smoke=False, text_teacher=False, teacher_url="http://127.0.0.1:8080/v1",
                     teacher_model="test", teacher_revision="revision", morethought=None,
                     teacher_limit=8, workers=1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(run_distill_500m, "probe_endpoint", lambda *_, **__: None)
    calls = []

    def run(module, *parameters):
        calls.append(module)
        if module == "corpus_100m":
            parameters[parameters.index("--output") + 1].touch()

    monkeypatch.setattr(run_distill_500m, "run", run)
    run_distill_500m.launch(args)
    assert calls == ["distill_teacher", "corpus_100m"]
    assert not run_distill_500m.needs_preparation(Namespace(stage="all", output=output))
