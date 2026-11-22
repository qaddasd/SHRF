import gzip
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

import experiments.curriculum as curriculum
from experiments.code_checks import check
from experiments.curriculum import (
    batch_cases,
    development_macro_bpb,
    encode,
    exact_scores,
    file_sha256,
    numeric_equal,
    prompt_bytes,
)
from experiments.curriculum_data import Exercise, openassistant_examples
from experiments.fable import ASSISTANT_END, IGNORE


def test_curriculum_masks_prompt_padding_and_evaluation_end_tag():
    row = Exercise("math", "What is 3+4?", "7", number="7")
    long_row = Exercise("writing_ru", "Напиши приветствие.", "Привет!")
    encoded = [encode(example, 160) for example in (row, long_row)]
    inputs, labels, valid, weights = batch_cases(encoded, "cpu")
    start = len(prompt_bytes(row.prompt)) - 1
    assert labels[0, start] == ord("7")
    assert weights[0, start] == 4
    assert (labels[0, :start] == IGNORE).all()
    assert torch.all(labels[valid == 0] == IGNORE)
    assert torch.all(weights[valid == 0] == 0)
    assert torch.equal(inputs[0, start+1:start+2], labels[0, start:start+1])
    _, validation, _, _ = batch_cases(encoded, "cpu", evaluation=True)
    assert (validation[0, start+1:start+1+len(ASSISTANT_END)] == IGNORE).all()
    assert numeric_equal("Answer: -4.00", "-4")
    assert not numeric_equal("Maybe -4, or 5", "-4")


def test_simple_python_functions_can_be_checked_without_execution():
    assert check("def solve(x):\n    return 1 + abs(x)", ((-2,), (4,)), lambda x: abs(x)+1) == (
        True, True,
    )
    assert check("def solve(xs):\n    return xs * 9999", (([1],),), len) == (True, False)
    assert check("42", ((1,),), abs) == (False, False)


def test_best_checkpoint_macro_excludes_official_gsm8k_test():
    scores = {"math": 2., "openassistant_en": 4., "gsm8k": 100.}
    assert development_macro_bpb(scores) == 3.
    with pytest.raises(ValueError, match="development domain"):
        development_macro_bpb({"gsm8k": 1.})


def test_exact_exam_keeps_raw_predictions(monkeypatch):
    class Model:
        def eval(self):
            pass

    monkeypatch.setattr(curriculum, "greedy", lambda *args, **kwargs: "7")
    case = Exercise("math", "What is 3+4?", "7", number="7")
    args = SimpleNamespace(device="cpu", context=160)
    result = exact_scores(Model(), {"math": [case]}, args)["math"]
    assert result["correct"] == 1
    assert result["rows"] == [
        {"prompt": case.prompt, "answer": "7", "prediction": "7", "correct": True},
    ]


def test_file_hash_matches_raw_input(tmp_path):
    path = tmp_path/"data.jsonl"
    payload = b'{"question":"3+4"}\n'
    path.write_bytes(payload)
    assert file_sha256(path) == hashlib.sha256(payload).hexdigest()


def test_openassistant_reconstructs_complete_ancestor_context(tmp_path):
    rows = [
        {"message_id": "root", "parent_id": None, "role": "prompter", "rank": 0,
         "text": "First question", "lang": "en", "deleted": False, "synthetic": False},
        {"message_id": "earlier", "parent_id": "root", "role": "assistant", "rank": 1,
         "text": "Earlier answer", "lang": "en", "deleted": False, "synthetic": False},
        {"message_id": "followup", "parent_id": "earlier", "role": "prompter", "rank": 0,
         "text": "Follow-up question", "lang": "en", "deleted": False, "synthetic": False},
        {"message_id": "answer", "parent_id": "followup", "role": "assistant", "rank": 0,
         "text": "Final answer", "lang": "en", "deleted": False, "synthetic": False},
        {"message_id": "broken-parent", "parent_id": "missing", "role": "prompter", "rank": 0,
         "text": "Missing context", "lang": "en", "deleted": False, "synthetic": False},
        {"message_id": "broken-answer", "parent_id": "broken-parent", "role": "assistant", "rank": 0,
         "text": "Must be skipped", "lang": "en", "deleted": False, "synthetic": False},
    ]
    path = tmp_path/"messages.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row)+"\n")
    cases = list(openassistant_examples(path))
    assert len(cases) == 1
    assert cases[0].prompt == (
        "User: First question\n\nAssistant: Earlier answer\n\nUser: Follow-up question"
    )
    assert cases[0].answer == "Final answer"
