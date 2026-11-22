import gzip
import json
from argparse import Namespace

from experiments import corpus_100m
from experiments.reasoning_data import ReasoningCase
from experiments.reasoning_tokenizer import ASSISTANT, END, FINAL, ReasoningTokenizer


def test_direct_math_reserves_official_problem_across_sources(tmp_path, monkeypatch):
    official_prompt = "What is the test answer?"
    train_prompts = ["What is the training answer?", "What is the second training answer?"]
    training_rows = [json.dumps({"question": question, "answer": "Explanation.\n#### 6"})
                     for question in train_prompts]
    (tmp_path / "train.jsonl").write_text("\n".join(training_rows), encoding="utf-8")
    (tmp_path / "test.jsonl").write_text(json.dumps({
        "question": official_prompt, "answer": "Explanation.\n#### 7"}), encoding="utf-8")

    def sources(args):
        yield "gsm8k", corpus_100m.gsm8k(args.gsm_train)
        yield "tensorov", [
            ReasoningCase("math", official_prompt + corpus_100m.DIRECT_SUFFIX, "leaked"),
            ReasoningCase("math", "A different training question?", "10"),
        ]
        yield "oasst-en", [ReasoningCase("en", "Hello there.", "Good day.")]
        yield "oasst-ru", [ReasoningCase("ru", "Привет!", "Здравствуйте.")]
        yield "teacher-math", [
            ReasoningCase("math", official_prompt, "7", "Do not train on this held-out explanation."),
            ReasoningCase("math", train_prompts[0], "6", "A different valid training explanation."),
            ReasoningCase("math", train_prompts[0], "6", "A duplicate teacher demonstration."),
        ]

    monkeypatch.setattr(corpus_100m, "raw_sources", sources)
    monkeypatch.setattr(corpus_100m, "split_bucket", lambda key, seed: 50)
    output = tmp_path / "corpus.json.gz"
    corpus_100m.prepare(Namespace(
        seed=42, context=128, vocab_size=320, vocabulary_from=None, gsm_answer_weight=4,
        gsm_train=tmp_path / "train.jsonl", gsm_test=tmp_path / "test.jsonl",
        tensorov=None, oasst=None, mbpp=None, sciq=None, numina=None, teacher_math=None,
        openmath=None, morethought=None, chart_train=None, chart_test=None,
        original=False, direct_math=True, output=output,
    ))
    with gzip.open(output, "rt", encoding="utf-8") as stream:
        corpus = json.load(stream)
    tokenizer = ReasoningTokenizer(corpus["words"])
    assert len(corpus["train"]["tensorov"]) == 1
    assert len(corpus["train"]["teacher-math"]) == 1
    assert "teacher-math" not in corpus["validation"]
    assert len(corpus["train"]["gsm8k"]) == len(corpus["train"]["gsm8k-direct"]) == 2
    direct_prompts = [tokenizer.decode(ids[1:ids.index(ASSISTANT)])
                      for ids, _, _ in corpus["train"]["gsm8k-direct"]]
    assert direct_prompts == [prompt + corpus_100m.DIRECT_SUFFIX for prompt in train_prompts]
    ids, labels, _ = corpus["validation"]["gsm8k-direct-test"][0]
    assert tokenizer.decode(ids[1:ids.index(ASSISTANT)]) == official_prompt + corpus_100m.DIRECT_SUFFIX
    assert labels[labels.index(FINAL)+1:labels.index(END)] == [ord("7")]
