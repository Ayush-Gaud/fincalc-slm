"""Small offline integration test. Model outputs here are deliberately synthetic."""

import json
import re
import zipfile
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from src import kaggle
from src.prepare_eval import bundle, prepare
from src.prompts import PROGRAM_PROMPT
from src.report import assess, choose_epoch, diagnostic, paired, summarize, training_report


def test_frozen_panels(tmp_path):
    data = prepare()
    archive = tmp_path / "bundle.zip"
    bundle(data, archive)
    with zipfile.ZipFile(archive) as package:
        data = json.loads(package.read("fincalc_eval_v2/cases.json"))
    assert data["evidence_format"] == "ordered-text-only-v2"
    for group in ("dev", "test", "demos", "diagnostic"):
        for row in data[group]:
            assert not re.search(r"(?m)^\s*(?:text|table)_\d+:", row["evidence"])
    assert [len(data[s]) for s in ("dev", "test", "diagnostic")] == [200, 1004, 24]
    assert not {r["id"] for r in data["dev"]}.intersection(data["policy"]["pilot_dev_ids"])
    assert len({(r["question"], r["evidence"]) for r in data["dev"]}) == 200
    assert data["audit"]["exact_overlap"]["train_test"] == 0
    assert sum("#0" in r["program"] for r in data["dev"]) == 75
    assert [r["id"] for r in data["demos"]] == data["policy"]["demonstrations"]


def case(key):
    return dict(id=key, question="What is the sum?", evidence="1 and 2",
                program="add(1, 2)", exe_ans=3)


def test_tie_break_and_guards():
    first = dict(assess("E2", case("a"), "add(1, 2)"), prompt_hash="abc")
    other = dict(first, run="epoch_2")
    assert choose_epoch({"E2": [first], "epoch_1": [dict(first, run="epoch_1")],
                         "epoch_2": [other]}) == "epoch_1"
    with pytest.raises(ValueError, match="inputs differ"):
        paired([first], [dict(other, prompt_hash="xyz")])
    with pytest.raises(ValueError, match="matched"):
        paired([first], [other, other])
    with pytest.raises(ValueError, match="pairs"):
        diagnostic([dict(first, id="D1-a")])


def test_wrapper_metrics():
    rows = [assess("E3", case(str(i)), p) for i, p in enumerate([
        "Program: divide(1, 0)", "Program: multiply(1, 2)", "Program: add(1, 2)", "add(1, 2)"
    ])]
    stats = summarize(rows)
    assert stats["newly_parsed"] == 3
    assert stats["recovered_correct"] == 1
    assert stats["wrapper_accuracy"] == .5


class FakeModel:
    def __init__(self):
        self.active_adapter = "default"
        self.peft_config = {"default": {}}

    def eval(self):
        pass

    def load_adapter(self, path, adapter_name, is_trainable):
        assert not is_trainable
        self.peft_config[adapter_name] = path

    def set_adapter(self, adapter):
        assert adapter in self.peft_config
        self.active_adapter = adapter

    @contextmanager
    def disable_adapter(self):
        prev, self.active_adapter = self.active_adapter, None
        try:
            yield
        finally:
            self.active_adapter = prev


def test_development_and_final_resume(tmp_path, monkeypatch):
    inputs = dict(revision="rev", evidence_format="ordered-text-only-v2",
                  policy={"demonstrations": ["demo"]}, demos=[case("demo")],
                  dev=[case("a"), case("b")], test=[case("c")],
                  diagnostic=[dict(case("V1-" + s), group="value") for s in "ab"])
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(inputs))
    config = dict(prompt=PROGRAM_PROMPT, dataset_commit="rev")
    (tmp_path / "config.json").write_text(json.dumps(config))
    for epoch in ("epoch_1", "epoch_2"):
        folder = tmp_path / epoch
        folder.mkdir()
        (folder / "adapter_model.safetensors").write_bytes(epoch.encode())
    tok = SimpleNamespace(pad_token_id=0, chat_template="demo",
                          apply_chat_template=lambda messages, **kw: json.dumps(messages))
    model = FakeModel()
    calls = []

    def fake_generate(model, tokenizer, texts, limit):
        calls.append(model.active_adapter)
        if len(calls) == 2:
            raise InterruptedError
        if model.active_adapter is None:
            output = "3" if "final numerical answer" in texts[0] else "add(1, 1)"
        else:
            output = "add(1, 2)" if "epoch_2" in model.active_adapter else "invalid"
        return [dict(raw=output, hit_limit=False) for _ in texts]

    monkeypatch.setattr(kaggle, "generate", fake_generate)
    out = tmp_path / "results"
    job = kaggle.Evaluation(model, tok, tmp_path, out, cases_path=path, batch_size=1)
    with pytest.raises(RuntimeError, match="development"):
        job.final()
    with pytest.raises(InterruptedError):
        job.development()
    assert model.active_adapter == "default"
    assert job.development() == "epoch_2"
    assert len(calls) == 9  # eight examples and the interrupted batch
    assert not (out / "test_E4.jsonl").exists()
    job.final()
    assert model.active_adapter == "default"
    assert json.loads((out / "test_E4.jsonl").read_text())["strict"] == "C"
    assert "W_to_C" in (out / "test_transitions.csv").read_text()
    assert (out / "pairs.csv").exists()
    attempted = len(calls)
    job.final()
    assert len(calls) == attempted
    changed = kaggle.Evaluation(model, tok, tmp_path, out, cases_path=path, system="changed")
    with pytest.raises(ValueError, match="Settings changed"):
        changed.development()


def test_training_history_check(tmp_path):
    rows = [dict(step=i, epoch=i, loss=.1, grad_norm=None) for i in (1, 2)]
    (tmp_path / "history.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "summary.json").write_text('{"steps": 2}')
    assert training_report(tmp_path, tmp_path) == rows
    (tmp_path / "summary.json").write_text('{"steps": 3}')
    with pytest.raises(ValueError, match="disagree"):
        training_report(tmp_path, tmp_path)
