import copy

import pytest

from src.paired_analysis import same_evidence_pairs


def fixture():
    cases = []

    def add(key, evidence, question=None, answer=1):
        cases.append(dict(id=key, evidence=evidence, question=question or f"Question {key}",
                          program=f"add(0, {answer})", exe_ans=answer))

    add("a1", "first", answer=1)
    add("a2", "first", answer=2)
    add("b1", "second", answer=1)
    add("b2", "second", answer=2)
    add("single", "single")
    for i in range(3):
        add(f"triple{i}", "triple", answer=i)
    add("same-q1", "same question", question="Same?", answer=1)
    add("same-q2", "same question", question="Same?", answer=2)
    add("same-a1", "same answer", answer=1)
    add("same-a2", "same answer", answer=1)

    def predictions(run):
        return [
            dict(id=c["id"], run=run, split="test", gold_exe_ans=c["exe_ans"],
                 gold_program=c["program"], raw=c["program"], strict="C")
            for c in cases
        ]

    e3, e4 = predictions("E3"), predictions("E4")
    e3[1].update(raw="add(0, 99)", strict="W")
    e3[3].update(raw="invalid", strict="F")
    e4[3].update(raw="add(0, 99)", strict="W")
    return cases, e3, e4


def test_counts_only_eligible_pairs_and_joint_execution():
    cases, e3, e4 = fixture()
    assert same_evidence_pairs(cases, e3, list(reversed(e4))) == {
        "all": {"pairs": 2, "E3": 0, "E4": 1},
        "jointly_executable": {"pairs": 1, "E3": 0, "E4": 1},
    }


@pytest.mark.parametrize("problem", [
    "missing", "extra", "duplicate", "reference", "program", "run", "status", "duplicate_case",
])
def test_rejects_inconsistent_inputs(problem):
    cases, e3, e4 = copy.deepcopy(fixture())
    if problem == "missing":
        e4.pop()
    elif problem == "extra":
        e4.append(dict(e4[0], id="extra"))
    elif problem == "duplicate":
        e4.append(dict(e4[0]))
    elif problem == "reference":
        e4[0]["gold_exe_ans"] = 99
    elif problem == "program":
        e4[0]["gold_program"] = "add(1, 0)"
    elif problem == "run":
        e4[0]["run"] = "E3"
    elif problem == "status":
        e4[0]["strict"] = "?"
    elif problem == "duplicate_case":
        cases.append(dict(cases[0]))
    with pytest.raises(ValueError):
        same_evidence_pairs(cases, e3, e4)


@pytest.mark.parametrize("run", ["E3", "E4"])
def test_rejects_stale_status_after_raw_output_changes(run):
    cases, e3, e4 = fixture()
    rows = e3 if run == "E3" else e4
    assert rows[0]["strict"] == "C"
    rows[0]["raw"] = "invalid"
    with pytest.raises(ValueError, match=f"{run}.*{rows[0]['id']}"):
        same_evidence_pairs(cases, e3, e4)


@pytest.mark.parametrize("field,value", [
    ("split", "dev"),
    ("split", None),
    ("raw", None),
    ("raw", 3),
])
def test_requires_test_split_and_string_output(field, value):
    cases, e3, e4 = fixture()
    if value is None:
        del e4[0][field]
    else:
        e4[0][field] = value
    with pytest.raises(ValueError):
        same_evidence_pairs(cases, e3, e4)


def test_pair_counts_use_recomputed_statuses(monkeypatch):
    from src import paired_analysis

    cases, e3, e4 = fixture()
    calls = []

    original = paired_analysis.assess

    def recording_assess(run, case, raw):
        calls.append((run, case["id"]))
        return original(run, case, raw)

    monkeypatch.setattr(paired_analysis, "assess", recording_assess)
    result = same_evidence_pairs(cases, e3, e4)
    assert len(calls) == 2 * len(cases)
    assert result["all"] == {"pairs": 2, "E3": 0, "E4": 1}
