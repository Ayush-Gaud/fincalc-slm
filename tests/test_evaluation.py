"""Test the evaluation with a fake model, so no GPU is needed."""

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from src import kaggle
from src.prepare_eval import input_key, prepare, task
from src.preprocessing import ROOT, eligible_examples
from src.prompts import PROGRAM_PROMPT
from src.report import assess, choose_epoch, diagnostic, paired, summarize


def case(key, **extra):
    return dict(id=key, question="What is the sum?", evidence="1 and 2",
                program="add(1, 2)", exe_ans=3, **extra)


def test_evaluation_questions():
    data = prepare()
    policy = json.loads((ROOT / "data/evaluation.json").read_text(encoding="utf-8"))
    train = {input_key(task(e)) for e in eligible_examples("train")}
    dev = {input_key(row) for row in data["dev"]}

    assert [len(data[s]) for s in ("dev", "test", "diagnostic")] == [200, 1004, 24]
    assert sum("#0" in row["program"] for row in data["dev"]) == 75
    assert [row["id"] for row in data["demos"]] == policy["demonstrations"]
    assert len(dev) == 200
    assert not dev & train
    assert not {input_key(row) for row in data["test"]} & train
    assert not {row["id"] for row in data["dev"]} & set(policy["pilot_dev_ids"])


def test_epoch_1_wins_a_tie():
    right, wrong = assess("E4", case("a"), "add(1, 2)"), assess("E4", case("a"), "add(1, 1)")
    assert choose_epoch({"epoch_1": [right], "epoch_2": [right]}) == "epoch_1"
    assert choose_epoch({"epoch_1": [wrong], "epoch_2": [right]}) == "epoch_2"


def test_paired_counts_changes():
    before = [assess("E3", case("a"), "add(1, 1)"), assess("E3", case("b"), "invalid")]
    after = [assess("E4", case("b"), "add(1, 2)"), assess("E4", case("a"), "add(1, 2)")]
    changes = paired(before, after)
    assert changes["W_to_C"] == changes["F_to_C"] == 1
    assert sum(changes.values()) == 2
    with pytest.raises(ValueError):
        paired(before, after[:1])


def test_pair_needs_both_answers_correct():
    rows = [assess("E4", case(key, group="value"), output) for key, output in (
        ("V1-a", "add(1, 2)"), ("V1-b", "add(1, 2)"),
        ("V2-a", "add(1, 2)"), ("V2-b", "add(1, 1)"),
    )]
    result = diagnostic(rows)
    assert (result["pairs"], result["both_correct"], result["value"]) == (2, 1, 1)


def test_wrapper_metrics():
    outputs = ["Program: divide(1, 0)", "Program: multiply(1, 2)", "Program: add(1, 2)", "add(1, 2)"]
    stats = summarize([assess("E3", case(str(i)), output) for i, output in enumerate(outputs)])
    assert stats["newly_parsed"] == 3
    assert stats["recovered_correct"] == 1
    assert stats["wrapper_accuracy"] == 0.5


class FakeModel:
    def __init__(self):
        self.active_adapter = "default"
        self.peft_config = {"default": {}}

    def eval(self):
        pass

    def load_adapter(self, path, adapter_name):
        self.peft_config[adapter_name] = path

    def set_adapter(self, name):
        self.active_adapter = name

    @contextmanager
    def disable_adapter(self):
        previous, self.active_adapter = self.active_adapter, None
        yield
        self.active_adapter = previous


def test_development_then_final(tmp_path, monkeypatch):
    cases = dict(dev=[case("a"), case("b")], test=[case("c")], demos=[case("demo")],
                 diagnostic=[case("V1-a", group="value"), case("V1-b", group="value")])
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    (tmp_path / "config.json").write_text(json.dumps({"prompt": PROGRAM_PROMPT}))
    used = []

    def fake_generate(model, tokenizer, prompts, max_new_tokens):
        used.append(model.active_adapter)
        output = {None: "add(1, 1)", "epoch_1": "invalid", "epoch_2": "add(1, 2)"}[model.active_adapter]
        return [{"raw": output, "hit_limit": False} for _ in prompts]

    monkeypatch.setattr(kaggle, "generate", fake_generate)
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kwargs: json.dumps(messages))
    out = tmp_path / "results"
    evaluation = kaggle.Evaluation(FakeModel(), tokenizer, tmp_path, out, tmp_path / "cases.json")

    assert evaluation.development() == "epoch_2"
    assert used == [None, None, "epoch_1", "epoch_2"]
    assert not (out / "test_E4.jsonl").exists()

    used.clear()
    evaluation.final()
    assert used == [None, None, None, "epoch_2", None, None, "epoch_2"]
    assert json.loads((out / "test_E3.jsonl").read_text())["strict"] == "W"
    assert json.loads((out / "test_E4.jsonl").read_text())["strict"] == "C"
    assert (out / "test_transitions.csv").exists()
    assert (out / "pairs.csv").exists()
