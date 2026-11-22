import json
import re
from collections import Counter

import torch

import experiments.reasoning as reasoning
from experiments.fable import IGNORE
from experiments.language import TinyDecoder
from experiments.reasoning import (
    choose_pool_kind,
    complete_tensorov_count,
    decode_batch,
    encode,
    exam_scores,
    make_batch,
    passed,
    stratified_arithmetic_exam,
)
from experiments.reasoning_data import (
    ReasoningCase,
    arithmetic_cases,
    school_cases,
    unpack_tensorov,
    verified_cases,
)
from experiments.reasoning_tokenizer import END, FINAL, WORK, ReasoningTokenizer


def test_long_prompt_prefill_passes_every_token_and_image_once():
    tokenizer = ReasoningTokenizer(())
    prompt = "This prefix carries a clue. " * 4
    seen = []
    frames = []
    pixels = torch.zeros(1, 3, 128, 128)

    def predict(ids, states=None, *, pixels=None):
        assert states == (sum(seen) if seen else None)
        seen.append(ids.shape[1])
        frames.append((ids.tolist()[0], pixels))
        logits = torch.zeros(1, ids.shape[1], len(tokenizer.bytes))
        logits[:, -1, END] = 1
        return logits, sum(seen), None

    assert decode_batch(predict, tokenizer, [prompt], "cpu", 16, 4, pixels=pixels) == [""]
    assert [token for ids, _ in frames for token in ids] == tokenizer.prompt(prompt)
    assert max(seen) <= 16 and len(seen) > 1
    assert frames[0][1] is pixels and all(image is None for _, image in frames[1:])


def test_tokenizer_round_trip_and_bilingual_compression():
    sentence = "Проверим русский текст и English text.\nЦифры 2026."
    tokenizer = ReasoningTokenizer.fit([sentence]*3, 420)
    tokens = tokenizer.encode(sentence)
    assert tokenizer.decode(tokens) == sentence
    assert len(tokens) < len(sentence.encode())
    assert tokenizer.decode(tokenizer.encode("Unseen 👋 юникод")) == "Unseen 👋 юникод"
    assert tokenizer.encode("123") == list(b"123")


def test_reasoning_and_answer_labels_at_correct_offsets():
    tokenizer = ReasoningTokenizer([])
    case = ReasoningCase("math", "3*8?", "24", "Multiply 3 by 8.")
    sample = encode(case, tokenizer, 100)
    ids, labels, weights, valid = make_batch([sample], "cpu")
    offset = len(tokenizer.prompt(case.prompt))-1
    assert (labels[0, :offset] == IGNORE).all()
    assert (weights[0, :offset] == 0).all()
    assert labels[0, offset] == WORK
    final_index = sample[1].index(FINAL)
    assert labels[0, final_index+1] == ord("2")
    assert weights[0, final_index+1] == 3
    assert labels[0, -1] == END
    assert ids.shape == valid.shape


def test_incomplete_tensorov_answer_does_not_learn_false_end():
    tokenizer = ReasoningTokenizer([])
    messages = [{"role": "user", "content": "Explain Rust lifetimes."},
                {"role": "assistant", "content": "Long answer. " * 18}]
    case = unpack_tensorov({"messages_json": json.dumps(messages), "domain": "rust"})
    assert case.domain == "code"
    assert encode(case, tokenizer, 80) is None
    ids, labels, weights = encode(case, tokenizer, 80, allow_prefix=True)
    assert len(ids) == len(labels) == len(weights) == 80
    assert END not in labels
    assert unpack_tensorov({"messages_json": "{invalid"}) is None


def test_code_probe_verifies_behavior_with_no_execution():
    case = ReasoningCase("code", "Write a linear function.", "def solve(x):\n    return 3 * x - 7")
    assert passed(case, "def solve(y):\n    return y*3-7")
    assert not passed(case, "def solve(y):\n    return y*3-8")


def test_arithmetic_splits_hold_out_operands_in_both_languages():
    train = {case.prompt.split(" ", 1)[1] for case in arithmetic_cases(62)}
    heldout = list(arithmetic_cases(62, heldout=True))
    assert train.isdisjoint(case.prompt.split(" ", 1)[1] for case in heldout)
    for english, russian in zip(heldout[::2], heldout[1::2], strict=True):
        assert english.prompt.split(" ", 1)[1] == russian.prompt.split(" ", 1)[1]
        assert english.answer == russian.answer


def test_school_split_keeps_bilingual_parameter_pairs_together():
    train = list(school_cases(62))
    test = list(school_cases(62, heldout=True))
    assert {row.prompt for row in train}.isdisjoint(row.prompt for row in test)
    assert {row.source.split("/")[1] for row in test} == {"arithmetic", "algebra", "physics", "word"}
    assert all(not row.work for row in test)
    assert any(row.work for row in train)
    for english, russian in zip(test[::2], test[1::2], strict=True):
        assert english.source == russian.source
        assert english.answer == russian.answer
        assert english.prompt.isascii() or english.source.endswith("/physics")
        assert not russian.prompt.isascii()


@torch.inference_mode()
def test_batched_reasoning_preserves_each_prompt_and_stream():
    torch.manual_seed(27)
    tokenizer = ReasoningTokenizer([])
    model = TinyDecoder("shrf_gated", width=8, layers=1, context=32,
                        vocab_size=len(tokenizer.bytes)).eval()
    prompts = ["Compute 3+4.", "What is 5+2? Give a number.", "3+4?"]
    batched = decode_batch(model, tokenizer, prompts, "cpu", 32, 6, show_work=True)
    serial = [decode_batch(model, tokenizer, [prompt], "cpu", 32, 6, show_work=True)[0]
              for prompt in prompts]
    assert batched == serial


def test_only_untruncated_tensorov_counts_as_complete():
    tokenizer = ReasoningTokenizer([])
    short = ReasoningCase("en", "Give a short answer.", "Done.",
                          source="tensorov/combined-reasoning-distill-cleaned")
    long = ReasoningCase("en", "Give a long answer.", "Long answer. "*30,
                         source="tensorov/combined-reasoning-distill-cleaned")
    complete = encode(short, tokenizer, 100, allow_prefix=True)
    truncated = encode(long, tokenizer, 100, allow_prefix=True)
    assert END in complete[1]
    assert END not in truncated[1]
    assert complete_tensorov_count({"en": {"tensorov": [truncated]}}) == 0
    assert complete_tensorov_count({"en": {"tensorov": [truncated, complete]}}) == 1


def test_tensorov_sampling_is_capped_by_unique_source_share():
    pool = {"tensorov": [object() for _ in range(4)], "other": [object() for _ in range(1496)]}

    class FixedRng:
        @staticmethod
        def random():
            return .01

    assert .002 < 4/1500 < .01 < .48
    assert choose_pool_kind(pool, FixedRng()) == "other"
    assert choose_pool_kind({"tensorov": pool["tensorov"]}, FixedRng()) == "tensorov"


def test_arithmetic_exam_is_paired_and_stratified_by_operation_and_language():
    exam = stratified_arithmetic_exam(arithmetic_cases(62, heldout=True))
    assert len(exam) == 32
    cells = Counter(
        (operation, "ru" if re.search("[А-Яа-яЁё]", case.prompt) else "en")
        for case in exam for operation in ("+", "-", "*", "/") if f" {operation} " in case.prompt
    )
    assert cells == {(operation, language): 4
                     for operation in ("+", "-", "*", "/") for language in ("en", "ru")}
    for english, russian in zip(exam[::2], exam[1::2], strict=True):
        assert english.prompt.split(" ", 1)[1] == russian.prompt.split(" ", 1)[1]
        assert english.answer == russian.answer


def test_physical_word_problems_never_remove_more_than_available():
    checked = 0
    english = re.compile(r"There are (\d+) boxes with (\d+) pencils each\. (\d+) were given away")
    russian = re.compile(r"В (\d+) коробках по (\d+) карандашей\. Отдали (\d+)\.")
    for case in verified_cases(62, 3500):
        match = english.search(case.prompt) or russian.search(case.prompt)
        if match:
            a, b, c = map(int, match.groups())
            assert 0 <= c <= a*b
            assert int(case.answer) == a*b-c >= 0
            checked += 1
    assert checked == 1750


def test_reasoning_exam_keeps_raw_predictions(monkeypatch):
    class Model:
        def eval(self):
            pass

    monkeypatch.setattr(reasoning, "byte_greedy", lambda *args, **kwargs: "7")
    case = ReasoningCase("math", "Compute 3 + 4.", "7")
    result = exam_scores(Model(), {"math": [case]}, "cpu", 100)["math"]
    assert result["correct"] == 1
    assert result["rows"] == [{
        "prompt": case.prompt, "answer": "7", "prediction": "7", "correct": True,
        "language": "en", "source": "verified",
    }]


def test_tensorov_multi_turn_prompt_includes_prior_context():
    root = unpack_tensorov({"messages": [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
    ]})
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "What about that answer?"},
        {"role": "assistant", "content": "Follow-up explanation."},
    ]
    followup = unpack_tensorov({"messages": messages})
    assert root.prompt == "First question"
    assert followup.prompt == (
        "User: Hi\n\nAssistant: First answer\n\nUser: What about that answer?"
    )
    assert followup.answer == "Follow-up explanation."
