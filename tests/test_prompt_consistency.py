import ast
import copy
import hashlib
import json
import subprocess
import sys
import zipfile

import pytest

from src import kaggle
from src.prepare_eval import bundle, prepare, task
from src.preprocessing import ROOT, SPLITS, eligible_examples, format_evidence
from src.prompts import PROGRAM_PROMPT

CASES_SHA256 = "82f00d5fd31ecb57727f7d3c5fa7ddad949743d33b74d6af28a0b28909364371"


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert not tokenize
        text = "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
        )
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text

    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens
        tokens = []
        while text:
            marker = next((m for m in ("<|im_start|>", "<|im_end|>") if text.startswith(m)), None)
            token = marker or text[0]
            tokens.append(token)
            text = text[len(token):]
        return {"input_ids": tokens}


@pytest.fixture(scope="module")
def training():
    notebook = json.loads((ROOT / "notebooks/fincalc_kaggle.ipynb").read_text(encoding="utf-8"))
    body = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        source = "\n".join("pass" if line.startswith("!") else line for line in source.splitlines())
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in ("build_prompt", "encode_training"):
                body.append(node)
            elif isinstance(node, ast.ImportFrom) and node.module in ("src.preprocessing", "src.prompts"):
                body.append(node)
            elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in ("PROGRAM_PROMPT", "MAX_LEN") for t in node.targets
            ):
                body.append(node)
    namespace = {"tokenizer": FakeTokenizer()}
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, "fincalc_kaggle.ipynb", "exec"), namespace)
    assert {"build_prompt", "encode_training", "PROGRAM_PROMPT"} <= namespace.keys()
    return namespace


@pytest.fixture(scope="module")
def evaluation_data():
    return prepare()


def evaluator(data, tokenizer):
    job = kaggle.Evaluation.__new__(kaggle.Evaluation)
    job.tokenizer = tokenizer
    job.cases = data
    job.template = json.loads(
        (ROOT / "results/summary/training_config.json").read_text(encoding="utf-8")
    )["prompt"]
    job.system = None
    return job


def example():
    return {
        "id": "sample",
        "pre_text": ["before"],
        "qa": {
            "question": "  What is the sum?  ",
            "gold_inds": {
                "text_1": " after ",
                "table_0": " table ",
                "text_0": " before ",
            },
            "program": "add(1, 2)",
            "exe_ans": 3,
            "answer": "3",
        },
    }


def test_training_and_evaluation_inputs_match(training, evaluation_data, monkeypatch):
    tokenizer = training["tokenizer"]
    job = evaluator(evaluation_data, tokenizer)
    # The fake tokenizer emits one token per character.
    monkeypatch.setitem(training, "MAX_LEN", 100000)
    assert training["PROGRAM_PROMPT"] == PROGRAM_PROMPT == job.template
    by_id = {e["id"]: e for split in SPLITS for e in eligible_examples(split)}
    for split in ("dev", "test"):
        for case in evaluation_data[split]:
            encoded = training["encode_training"](by_id[case["id"]])
            prompt = job.prompt("E2", case)
            assert prompt == job.prompt("E4", case)
            assert prompt.endswith("<|im_start|>assistant\n")
            prompt_ids = tokenizer(prompt)["input_ids"]
            assert encoded["input_ids"][:len(prompt_ids)] == prompt_ids
            assert encoded["labels"][:len(prompt_ids)] == [-100] * len(prompt_ids)


def test_evidence_keys_only_control_order(training, evaluation_data):
    e = example()
    prompt = training["build_prompt"](e)
    assert "Evidence:\nbefore\ntable\nafter\n\nQuestion:\nWhat is the sum?\n" == prompt[
        prompt.index("Evidence:"):
    ]
    for key in e["qa"]["gold_inds"]:
        assert key not in prompt
    e["qa"]["gold_inds"] = dict(reversed(list(e["qa"]["gold_inds"].items())))
    assert format_evidence(e) == "before\ntable\nafter"
    assert training["build_prompt"](e) == prompt


def test_query_targets_do_not_enter_inputs(training, evaluation_data):
    tokenizer = training["tokenizer"]
    job = evaluator(evaluation_data, tokenizer)
    e = example()
    changed = copy.deepcopy(e)
    changed["qa"].update(program="multiply(8, 9)", exe_ans=72, answer="72")
    assert training["build_prompt"](e) == training["build_prompt"](changed)
    for run in ("E2", "E3", "E4"):
        assert job.prompt(run, task(e)) == job.prompt(run, task(changed))

    encoded = training["encode_training"](e)
    prompt_ids = tokenizer(job.prompt("E4", task(e)))["input_ids"]
    target = tokenizer("add(1, 2)<|im_end|>")["input_ids"]
    assert encoded["labels"] == [-100] * len(prompt_ids) + target
    assert encoded["input_ids"] == prompt_ids + target
    assert encoded["labels"][-1] == "<|im_end|>"


def test_three_shot_uses_frozen_demonstrations(training, evaluation_data):
    tokenizer = training["tokenizer"]
    job = evaluator(evaluation_data, tokenizer)
    policy = json.loads((ROOT / "data/evaluation.json").read_text(encoding="utf-8"))
    demos = evaluation_data["demos"]
    assert [d["id"] for d in demos] == policy["demonstrations"]
    assert len(demos) == 3
    case = evaluation_data["test"][0]
    messages = []
    for demo in demos:
        messages.extend([
            {"role": "user", "content": PROGRAM_PROMPT.format(
                evidence=demo["evidence"], question=demo["question"])},
            {"role": "assistant", "content": demo["program"]},
        ])
    messages.append({"role": "user", "content": PROGRAM_PROMPT.format(
        evidence=case["evidence"], question=case["question"])})
    expected = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert job.prompt("E3", case) == expected


def test_evaluation_uses_saved_training_prompt(training, evaluation_data):
    job = evaluator(evaluation_data, training["tokenizer"])
    job.template = "Saved prompt: {evidence} / {question}"
    case = task(example())
    assert "Saved prompt: before\ntable\nafter / What is the sum?" in job.prompt("E4", case)


def test_bundle_is_frozen_and_imports_independently(tmp_path, evaluation_data):
    archive = tmp_path / "eval.zip"
    bundle(evaluation_data, archive)
    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(archive) as z:
        payload = z.read("fincalc_eval_v2/cases.json")
        z.extractall(extracted)
    assert hashlib.sha256(payload).hexdigest() == CASES_SHA256
    data = json.loads(payload)
    assert [len(data[s]) for s in ("dev", "test", "diagnostic")] == [200, 1004, 24]
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import fincalc_eval_v2.kaggle as k; "
        "assert 'src' not in sys.modules; "
        "print(k.__file__)"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, str(extracted)],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )
    assert str(extracted) in result.stdout
