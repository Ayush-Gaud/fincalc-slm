"""Check that training and evaluation give the model the same prompt."""

import ast
import copy
import json

import pytest

from src.kaggle import Evaluation
from src.prepare_eval import prepare, task
from src.preprocessing import ROOT, eligible_examples, format_evidence
from src.prompts import PROGRAM_PROMPT


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n"


@pytest.fixture(scope="module")
def build_prompt():
    """Load build_prompt from the training notebook."""
    notebook = json.loads((ROOT / "notebooks/fincalc_training.ipynb").read_text(encoding="utf-8"))
    source = next("".join(cell["source"]) for cell in notebook["cells"]
                  if "def build_prompt" in "".join(cell["source"]))
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "build_prompt")
    namespace = dict(tokenizer=FakeTokenizer(), PROGRAM_PROMPT=PROGRAM_PROMPT,
                     format_evidence=format_evidence)
    exec(ast.unparse(function), namespace)
    return namespace["build_prompt"]


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    (folder / "cases.json").write_text(json.dumps(prepare()), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps({"prompt": PROGRAM_PROMPT}), encoding="utf-8")
    return Evaluation(None, FakeTokenizer(), folder, folder / "results", folder / "cases.json")


def test_training_and_evaluation_prompts_match(build_prompt, evaluation):
    for split in ("dev", "test"):
        examples = {e["id"]: e for e in eligible_examples(split)}
        for case in evaluation.cases[split]:
            prompt = build_prompt(examples[case["id"]])
            assert prompt == evaluation.prompt("E2", case) == evaluation.prompt("E4", case)


def test_answer_does_not_appear_in_the_prompt(build_prompt, evaluation):
    example = eligible_examples("test")[0]
    changed = copy.deepcopy(example)
    changed["qa"].update(program="multiply(8, 9)", exe_ans=72, answer="72")
    assert build_prompt(example) == build_prompt(changed)
    for run in ("E1", "E2", "E3", "E4"):
        assert evaluation.prompt(run, task(example)) == evaluation.prompt(run, task(changed))


def test_three_shot_prompt_contains_the_demonstrations(evaluation):
    case = evaluation.cases["test"][0]
    prompt = evaluation.prompt("E3", case)
    positions = [prompt.index(f"<|im_start|>assistant\n{demo['program']}<|im_end|>")
                 for demo in evaluation.cases["demos"]]
    assert len(positions) == 3
    assert positions == sorted(positions)
    assert prompt.endswith(evaluation.prompt("E2", case))
