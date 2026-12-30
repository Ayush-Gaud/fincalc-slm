from src.paired_analysis import find_pairs, same_evidence_pairs


def case(key, evidence, answer, question=None):
    return dict(id=key, evidence=evidence, question=question or f"Question {key}",
                program=f"add(0, {answer})", exe_ans=answer)


CASES = [
    case("a1", "first", 1), case("a2", "first", 2),
    case("b1", "second", 1), case("b2", "second", 2),
    case("single", "single", 1),
    case("t1", "three questions", 1), case("t2", "three questions", 2), case("t3", "three questions", 3),
    case("q1", "same question", 1, "Same?"), case("q2", "same question", 2, "Same?"),
    case("s1", "same answer", 1), case("s2", "same answer", 1),
]


def predictions(**changed):
    return [dict(id=c["id"], raw=changed.get(c["id"], c["program"])) for c in CASES]


def test_find_pairs():
    assert find_pairs(CASES) == [("a1", "a2"), ("b1", "b2")]


def test_counts_pairs_with_both_answers_correct():
    e3 = predictions(a2="add(0, 99)", b2="invalid")
    e4 = predictions(b2="add(0, 99)")
    assert same_evidence_pairs(CASES, e3, e4) == {
        "all": {"pairs": 2, "E3": 0, "E4": 1},
        "jointly_executable": {"pairs": 1, "E3": 0, "E4": 1},
    }
