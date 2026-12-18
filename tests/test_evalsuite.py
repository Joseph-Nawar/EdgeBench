import ast
import operator
from collections import Counter

import pytest

from edgebench.evalsuite import build_prompt, extract_json, extract_number, grade, load_suite, select_tasks

TASKS = load_suite()["tasks"]

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def safe_eval(expr):
    """Tiny arithmetic evaluator for verifying expected answers (no eval())."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.BinOp):
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.Call) and n.func.id == "sum":
            return sum(ev(n.args[0]))
        if isinstance(n, ast.Call) and n.func.id == "range":
            return range(*[ev(a) for a in n.args])
        raise ValueError(ast.dump(n))
    return ev(ast.parse(expr, mode="eval"))


def test_suite_shape():
    assert len(TASKS) == 36
    assert Counter(t["category"] for t in TASKS) == {
        "arithmetic": 9, "logic": 9, "json_extraction": 9, "instruction_following": 9}
    assert len({t["id"] for t in TASKS}) == 36


@pytest.mark.parametrize("task", [t for t in TASKS if "expr" in t], ids=lambda t: t["id"])
def test_expected_numbers_are_correct(task):
    assert safe_eval(task["expr"]) == pytest.approx(task["expected"])


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["id"])
def test_reference_passes_and_wrong_fails(task):
    assert grade(task, task["reference_response"])["correct"], task["id"]
    assert not grade(task, task["wrong_response"])["correct"], task["id"]


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["id"])
def test_empty_response_fails(task):
    assert not grade(task, "")["correct"]


def test_number_extraction_variants():
    assert extract_number("**Answer:** $1,830.00") == 1830
    assert extract_number("so it's 12 then 45\nAnswer: 45") == 45
    assert extract_number("The result is 64.") == 64
    assert extract_number("no digits") is None


def test_choice_grader_variants():
    t = next(x for x in TASKS if x["id"] == "logic-09")
    assert grade(t, "Counting forward...\n**Answer: Saturday**")["correct"]
    assert grade(t, "Saturday")["correct"]
    assert not grade(t, "Answer: Sunday")["correct"]
    t5 = next(x for x in TASKS if x["id"] == "logic-05")
    assert grade(t5, "Answer: Position 4")["correct"]


def test_json_extraction_with_prose_and_fences():
    assert extract_json('Here you go:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json("not json") is None
    t = next(x for x in TASKS if x["id"] == "json-08")
    assert grade(t, '{"respondents": "1,250", "yes_percent": "64%"}')["correct"]  # lenient numeric strings
    assert not grade(t, '{"respondents": 1250}')["correct"]  # missing key


def test_json_bool_not_confused_with_int():
    t = next(x for x in TASKS if x["id"] == "json-09")
    assert not grade(t, '{"open_weekends": 0, "free_parking": 1}')["correct"]


def test_select_tasks_limit_and_prompts():
    sub = select_tasks(1)
    assert len(sub) == 4 and len({t["category"] for t in sub}) == 4
    assert "Answer:" in build_prompt(next(t for t in TASKS if t["grader"] == "number"))
