from src.executor import execute_program, numbers_match
from src.preprocessing import (
    eligible_examples,
    exclusion_reason,
    format_evidence,
    load_split,
    ordered_gold_evidence,
)


def test_keep_counts_match_frozen_filter():
    expected = {"train": 5424, "dev": 767, "test": 1004}
    for split, count in expected.items():
        assert len(eligible_examples(split)) == count


def test_kept_gold_programs_reproduce_exe_ans():
    for split in ("train", "dev", "test"):
        for example in eligible_examples(split):
            executed = execute_program(example["qa"]["program"])
            assert executed.ok, example["id"]
            assert numbers_match(executed.value, example["qa"]["exe_ans"]), example["id"]


def test_greater_and_table_ops_are_excluded():
    train = {example["id"]: example for example in load_split("train")}
    # three-step greater program from the raw file
    greater = next(
        example
        for example in train.values()
        if "greater(" in example["qa"]["program"]
    )
    assert exclusion_reason(greater) is not None


def test_gold_evidence_is_source_ordered():
    example = next(
        example
        for example in load_split("train")
        if example["id"] == "PNC/2012/page_110.pdf-3"
    )
    keys = [key for key, _ in ordered_gold_evidence(example)]
    assert set(keys) == {"table_7", "text_5"}
    evidence = format_evidence(example)
    assert evidence == "\n".join(text.strip() for _, text in ordered_gold_evidence(example))
    assert "15553" in evidence
    assert "7376" in evidence
    pre_len = len(example["pre_text"])
    if 5 < pre_len:
        assert keys == ["text_5", "table_7"]
    else:
        assert keys == ["table_7", "text_5"]


def test_labels_are_only_used_for_ordering():
    ex = {"pre_text": ["intro"], "qa": {"gold_inds": {
        "text_1": " conclusion ", "table_2": " values ", "text_0": " intro "
    }}}
    assert format_evidence(ex) == "intro\nvalues\nconclusion"
