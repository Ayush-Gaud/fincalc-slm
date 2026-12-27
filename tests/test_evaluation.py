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
        (folder / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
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

@pytest.fixture
def completed_dev(tmp_path, monkeypatch):
    inputs = dict(revision="rev", evidence_format="ordered-text-only-v2",
                  policy={"demonstrations": ["demo"]}, demos=[case("demo")],
                  dev=[case("a"), case("b")], test=[case("c")],
                  diagnostic=[dict(case("V1-" + s), group="value") for s in "ab"])
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(inputs), encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps(dict(prompt=PROGRAM_PROMPT, dataset_commit="rev")), encoding="utf-8")
    for epoch in ("epoch_1", "epoch_2"):
        folder = tmp_path / epoch
        folder.mkdir()
        (folder / "adapter_model.safetensors").write_bytes(epoch.encode())
        (folder / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    tok = SimpleNamespace(pad_token_id=0, chat_template="demo",
                          apply_chat_template=lambda messages, **kw: json.dumps(messages))
    model = FakeModel()
    calls = []

    def fake_generate(model, tokenizer, texts, limit):
        calls.append(model.active_adapter)
        if model.active_adapter is None:
            output = "3" if "final numerical answer" in texts[0] else "add(1, 1)"
        else:
            output = "add(1, 2)" if "epoch_2" in model.active_adapter else "invalid"
        return [dict(raw=output, hit_limit=False) for _ in texts]

    monkeypatch.setattr(kaggle, "generate", fake_generate)
    out = tmp_path / "results"

    def make_job():
        return kaggle.Evaluation(model, tok, tmp_path, out, cases_path=path, batch_size=1)

    job = make_job()
    assert job.development() == "epoch_2"
    calls.clear()
    return SimpleNamespace(job=job, make_job=make_job, out=out, calls=calls,
                           inputs=inputs, path=path)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def assert_final_blocked(env):
    before = {p.name: p.read_bytes() for p in env.out.iterdir()}
    with pytest.raises((ValueError, RuntimeError)):
        env.job.final()
    assert env.calls == []
    assert {p.name: p.read_bytes() for p in env.out.iterdir()} == before


def test_resume_does_not_reuse_stale_correct_score(completed_dev):
    env = completed_dev
    path = env.out / "dev_epoch_2.jsonl"
    rows = read_rows(path)
    assert rows[0]["strict"] == "C"
    rows[0]["raw"] = "invalid"
    write_rows(path, rows)
    try:
        result = env.job._predict("dev", "epoch_2", "epoch_2")
    except ValueError:
        pass
    else:
        assert result[0]["strict"] == "F"
        assert result[0]["strict_value"] is None
    assert env.calls == []


@pytest.mark.parametrize("field,value", [
    ("exe_ans", 4),
    ("program", "add(2, 1)"),
])
def test_resume_rejects_changed_reference(completed_dev, field, value):
    env = completed_dev
    env.inputs["dev"][0][field] = value
    env.path.write_text(json.dumps(env.inputs), encoding="utf-8")
    job = env.make_job()
    with pytest.raises(ValueError):
        job._predict("dev", "epoch_2", "epoch_2")
    assert env.calls == []


def test_final_rejects_losing_epoch(completed_dev):
    env = completed_dev
    path = env.out / "selection.json"
    selection = json.loads(path.read_text(encoding="utf-8"))
    selection["selected"] = "epoch_1"
    path.write_text(json.dumps(selection), encoding="utf-8")
    assert_final_blocked(env)


@pytest.mark.parametrize("run", ["E2", "E3", "epoch_1", "epoch_2"])
def test_final_rejects_missing_development_prediction(completed_dev, run):
    env = completed_dev
    path = env.out / f"dev_{run}.jsonl"
    write_rows(path, read_rows(path)[:1])
    assert_final_blocked(env)


def test_final_rejects_missing_development_file(completed_dev):
    env = completed_dev
    (env.out / "dev_E3.jsonl").unlink()
    assert_final_blocked(env)


@pytest.mark.parametrize("location", ["final", "interior"])
def test_resume_reports_malformed_line_and_preserves_file(completed_dev, location):
    env = completed_dev
    path = env.out / "dev_epoch_2.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    if location == "final":
        content = lines[0] + lines[1][:20]
        number = 2
    else:
        content = lines[0] + "{broken\n" + lines[1]
        number = 2
    path.write_text(content, encoding="utf-8")
    original = path.read_bytes()
    with pytest.raises(ValueError) as error:
        env.job._predict("dev", "epoch_2", "epoch_2")
    message = str(error.value)
    assert path.name in message
    assert f"line {number}" in message
    assert "new output folder" in message
    assert path.read_bytes() == original
    assert env.calls == []


@pytest.mark.parametrize("problem", ["duplicate", "unknown", "non_string_raw"])
def test_resume_rejects_invalid_saved_rows(completed_dev, problem):
    env = completed_dev
    path = env.out / "dev_epoch_2.jsonl"
    rows = read_rows(path)
    if problem == "duplicate":
        rows.append(dict(rows[0]))
    elif problem == "unknown":
        rows[0]["id"] = "unknown"
    else:
        rows[0]["raw"] = 3
    write_rows(path, rows)
    with pytest.raises(ValueError):
        env.job._predict("dev", "epoch_2", "epoch_2")
    assert env.calls == []


def test_valid_resume_generates_nothing(completed_dev):
    env = completed_dev
    before = read_rows(env.out / "dev_epoch_2.jsonl")
    assert env.job.development() == "epoch_2"
    assert read_rows(env.out / "dev_epoch_2.jsonl") == before
    assert env.calls == []


def test_changed_adapter_config_cannot_reuse_cache(completed_dev):
    env = completed_dev
    protocol = json.loads((env.out / "protocol.json").read_text(encoding="utf-8"))
    assert set(protocol["adapter_config_sha256"]) == {"epoch_1", "epoch_2"}
    assert protocol["scorer_version"] == kaggle.SCORER_VERSION
    assert set(protocol["runtime_identity"].values()) == {"unknown"}
    config = env.job.run_dir / "epoch_2" / "adapter_config.json"
    config.write_text('{"r": 8}', encoding="utf-8")
    with pytest.raises(ValueError, match="Adapter files changed"):
        env.job.final()
    changed = env.make_job()
    with pytest.raises(ValueError, match="new output folder"):
        changed.development()
    with pytest.raises(ValueError, match="new output folder"):
        changed.final()
    assert env.calls == []


@pytest.mark.parametrize("component", ["base", "base_revision", "tokenizer", "tokenizer_revision"])
def test_mismatched_runtime_identity_is_rejected(completed_dev, component):
    env = completed_dev
    job = env.job
    config = dict(job.config, model="org/model", revision="abc123")
    (job.run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    job.model.config = SimpleNamespace(_name_or_path="org/model", _commit_hash="abc123")
    job.tokenizer.name_or_path = "org/model"
    job.tokenizer.init_kwargs = {"revision": "abc123"}
    out = job.output.parent / "identity-results"
    matching = kaggle.Evaluation(job.model, job.tokenizer, job.run_dir, out, cases_path=env.path)
    matching.development()
    env.calls.clear()

    if component == "base":
        job.model.config._name_or_path = "org/other"
    elif component == "base_revision":
        job.model.config._commit_hash = "different"
    elif component == "tokenizer":
        job.tokenizer.name_or_path = "org/other"
    else:
        job.tokenizer.init_kwargs = {"revision": "different"}
    with pytest.raises(ValueError, match="training used"):
        kaggle.Evaluation(job.model, job.tokenizer, job.run_dir, out, cases_path=env.path)
    with pytest.raises(ValueError, match="training used"):
        matching.final()
    assert env.calls == []


def test_old_protocol_is_preserved_and_rejected(completed_dev):
    env = completed_dev
    path = env.out / "protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    del protocol["protocol_version"]
    path.write_text(json.dumps(protocol), encoding="utf-8")
    original = path.read_bytes()
    with pytest.raises(ValueError, match="older.*new output folder"):
        env.make_job()
    assert path.read_bytes() == original
    assert env.calls == []


def test_failed_batch_write_preserves_previous_predictions(completed_dev, monkeypatch):
    env = completed_dev
    path = env.out / "dev_epoch_2.jsonl"
    rows = read_rows(path)
    write_rows(path, rows[:1])
    original = path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("simulated write failure")

    monkeypatch.setattr(kaggle.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated write failure"):
        env.job._predict("dev", "epoch_2", "epoch_2")
    assert path.read_bytes() == original
    assert not list(env.out.glob("*.tmp"))


@pytest.mark.parametrize("saved_file", ["dev_E2.jsonl", "test_E1.jsonl", "selection.json"])
def test_development_rejects_saved_results_without_protocol(completed_dev, tmp_path, saved_file):
    import shutil

    env = completed_dev
    if saved_file.startswith("test_"):
        env.job.final()
        env.calls.clear()
    restored = tmp_path / "restored"
    restored.mkdir()
    shutil.copy2(env.out / saved_file, restored / saved_file)
    before = {p.name: p.read_bytes() for p in restored.iterdir()}

    job = kaggle.Evaluation(
        env.job.model, env.job.tokenizer, env.job.run_dir, restored,
        cases_path=env.path, batch_size=1, max_new_tokens=1,
    )
    with pytest.raises(ValueError, match="protocol.json"):
        job.development()
    assert {p.name: p.read_bytes() for p in restored.iterdir()} == before
    assert env.calls == []


def test_development_starts_after_preview_files(completed_dev, tmp_path):
    env = completed_dev
    out = tmp_path / "preview-only"
    out.mkdir()
    (out / "training_epochs.csv").write_text("epoch,steps\n", encoding="utf-8")
    (out / "training_curves.png").write_bytes(b"preview")
    job = kaggle.Evaluation(
        env.job.model, env.job.tokenizer, env.job.run_dir, out,
        cases_path=env.path, batch_size=1,
    )
    assert job.development() == "epoch_2"
    assert (out / "protocol.json").exists()
    assert len(env.calls) == 8


def test_adapter_name_includes_configuration(completed_dev, tmp_path):
    env = completed_dev
    model = env.job.model
    loaded = []
    original_load = model.load_adapter

    def record_load(path, adapter_name, is_trainable):
        loaded.append(adapter_name)
        original_load(path, adapter_name, is_trainable)

    model.load_adapter = record_load

    def run(folder):
        job = kaggle.Evaluation(
            model, env.job.tokenizer, env.job.run_dir, tmp_path / folder,
            cases_path=env.path, batch_size=1,
        )
        job._predict("dev", "epoch_2", "epoch_2")
        return job.adapters["epoch_2"]

    first = env.job.adapters["epoch_2"]
    assert run("unchanged") == first
    assert loaded == []

    config = env.job.run_dir / "epoch_2" / "adapter_config.json"
    config.write_text('{"r": 16, "lora_alpha": 64}', encoding="utf-8")
    second = run("changed-config")
    assert second != first
    assert loaded == [second]
    assert run("changed-config-again") == second
    assert loaded == [second]
