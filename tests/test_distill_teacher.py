import io
from argparse import Namespace

import pytest

from experiments import chartqa
from experiments.chartqa import chart_equal
from experiments.distill_teacher import (
    accepted_solution,
    cached_demonstrations,
    check_solution,
)


def test_only_complete_teacher_solutions_with_correct_final_answer_are_accepted():
    assert accepted_solution("Multiply 6 by 7.\nFINAL: 42", "42") == "Multiply 6 by 7."
    assert accepted_solution("Multiply 6 by 7.\nFINAL: 41", "42") is None
    assert accepted_solution("Multiply 6 by 7.\nFINAL: 42\nor 41", "42") is None
    assert accepted_solution("Multiply 6 by 7.\nFINAL: 41\nFINAL: 42", "42") is None
    assert accepted_solution("<think>scratch work</think>\nFINAL: 42", "42") is None


def test_chart_scoring_checks_numeric_tolerance_and_exact_years():
    assert chart_equal("104", "100")
    assert not chart_equal("106", "100")
    assert not chart_equal("2020", "2019")
    assert chart_equal("North   America", "north america")


def test_chart_rows_exclude_reencoded_test_images_beyond_selection_limit(tmp_path, monkeypatch):
    image_module = pytest.importorskip("PIL.Image")

    def row(color, compression, question):
        image = image_module.new("RGB", (12, 12), color)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=compression)
        return {"image": {"bytes": buffer.getvalue()}, "query": question, "label": [color]}

    test = [row("blue", 1, "First?"), row("red", 1, "Second?")]
    train = [row("red", 9, "Leaked?"), row("green", 9, "Text?"), row("green", 1, " Text? ")]
    monkeypatch.setattr(chartqa, "records", lambda path: iter(test if path == tmp_path/"test" else train))
    _, reserved, _ = chartqa.import_charts(tmp_path/"test", tmp_path, 1, set())
    rows, _, counts = chartqa.import_charts(tmp_path/"train", tmp_path, 5, reserved)
    assert [row["prompt"] for row in rows] == ["Text?"]
    assert counts["reserved_image"] == counts["duplicate"] == 1


def test_teacher_caches_attempt_outcomes_by_revision(tmp_path):
    args = Namespace(cache=tmp_path/"cache.sqlite", base_url="http://localhost:8080/v1",
                     model="test", revision="abc", max_tokens=100, attempts=2,
                     temperature=.4, seed=42, workers=1)
    rows = [{"prompt": "Observed color?", "answer": "Blue"}]
    answers = iter([("Cropped response", "length"), ("The pixel is blue.\nFINAL: Blue", "stop")])

    def request(row):
        return check_solution(*next(answers), row["answer"], chart_equal)

    expected = [{"work": "The pixel is blue.", "attempts": ["truncated", "accepted"]}]
    assert cached_demonstrations(args, "prompt", rows, request) == expected
    assert cached_demonstrations(args, "prompt", rows, request) == expected
    args.revision = "def"
    rejected = cached_demonstrations(args, "prompt", rows, lambda _: (None, "wrong_answer"))
    assert rejected == [{"work": None, "attempts": ["wrong_answer", "wrong_answer"]}]
