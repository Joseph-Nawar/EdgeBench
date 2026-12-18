"""Custom objectively-graded task suite. Graders are deterministic; no LLM judge, no code execution."""

from __future__ import annotations

import json
import re
import string
from functools import lru_cache
from importlib import resources

FORMAT_SUFFIX = {
    "number": "\n\nKeep any working brief, then give the final answer on the last line in the form 'Answer: <number>'.",
    "choice": "\n\nGive the final answer on the last line in the form 'Answer: <answer>'.",
    "json_fields": "\n\nRespond with only a single JSON object using exactly those keys.",
    "rules": "",
}

_NUM = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"


@lru_cache(maxsize=1)
def load_suite() -> dict:
    return json.loads(resources.files("edgebench").joinpath("data/tasks.json").read_text())


def select_tasks(limit_per_category: int | None = None) -> list[dict]:
    tasks = load_suite()["tasks"]
    if limit_per_category is None:
        return list(tasks)
    seen: dict[str, int] = {}
    out = []
    for t in tasks:
        if seen.get(t["category"], 0) < limit_per_category:
            out.append(t)
            seen[t["category"]] = seen.get(t["category"], 0) + 1
    return out


def build_prompt(task: dict) -> str:
    return task["prompt"] + FORMAT_SUFFIX[task["grader"]]


# ---------------------------------------------------------------- helpers

def _strip_md(s: str) -> str:
    return s.replace("**", "").replace("__", "").replace("`", "").strip()


def extract_answer_line(text: str) -> str | None:
    """Text after the last 'Answer:' marker (first line only), markdown removed."""
    matches = list(re.finditer(r"answer\s*[:：]\s*(.*)", _strip_md(text), flags=re.IGNORECASE))
    if not matches:
        return None
    return matches[-1].group(1).strip().splitlines()[0].strip() if matches[-1].group(1).strip() else None


def _to_float(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def extract_number(text: str) -> float | None:
    line = extract_answer_line(text)
    for source in ([line] if line else []) + [_strip_md(text)]:
        nums = re.findall(_NUM, source.replace("$", ""))
        if nums:
            # In the answer line take the first number; in free text the last one.
            return _to_float(nums[0] if source is line else nums[-1])
    return None


def _norm(s: str) -> str:
    s = _strip_md(s).lower().strip()
    return s.strip(string.punctuation + " ").strip()


def extract_json(text: str):
    s = _strip_md(text.replace("```json", "```"))
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(s[i:])
                return obj
            except json.JSONDecodeError:
                continue
    return None


def _values_equal(got, want) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return isinstance(got, bool) and isinstance(want, bool) and got == want
    if isinstance(want, (int, float)):
        if isinstance(got, str):
            got = _to_float(got.strip().rstrip("%"))
        return isinstance(got, (int, float)) and abs(float(got) - float(want)) < 1e-6
    if isinstance(want, str):
        return isinstance(got, str) and got.strip().lower() == want.strip().lower()
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(
            _values_equal(g, w) for g, w in zip(got, want))
    return got == want


def _words(text: str) -> list[str]:
    return [w for w in (t.strip(string.punctuation) for t in text.split()) if w]


def _check_rule(rule: dict, text: str) -> bool:
    t = text.strip()
    kind = rule["type"]
    if kind == "word_count":
        return len(_words(t)) == rule["eq"]
    if kind == "all_uppercase":
        letters = [c for c in t if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if kind == "bullet_lines":
        lines = [ln.rstrip() for ln in t.splitlines() if ln.strip()]
        bullets = [ln for ln in lines if ln.startswith(rule["prefix"])]
        return len(bullets) == rule["eq"] and (not rule.get("only") or len(bullets) == len(lines))
    if kind == "ends_with_word":
        ws = t.rstrip(string.punctuation + " ").split()
        return bool(ws) and ws[-1].strip(string.punctuation) == rule["word"]
    if kind == "max_lines":
        return len([ln for ln in t.splitlines() if ln.strip()]) <= rule["eq"]
    if kind == "regex_full":
        return re.fullmatch(rule["pattern"], t) is not None
    if kind == "lowercase_no_punct":
        return bool(t) and not any(c.isupper() for c in t) and not any(c in string.punctuation for c in t)
    if kind == "contains":
        return rule["text"].lower() in t.lower()
    if kind == "json_equals":
        return extract_json(t) == rule["value"] and t.lstrip().startswith(("[", "{", "```"))
    if kind == "equals_normalized":
        return _norm(t) == rule["text"]
    if kind == "lines_equal":
        return [ln.strip() for ln in t.splitlines() if ln.strip()] == rule["lines"]
    raise ValueError(f"unknown rule type {kind}")


# ---------------------------------------------------------------- grading

def grade(task: dict, response: str) -> dict:
    """Return {'correct': bool, 'extracted': ..., 'detail': str}."""
    g = task["grader"]
    if g == "number":
        got = extract_number(response)
        ok = got is not None and abs(got - float(task["expected"])) <= 1e-6 * max(1.0, abs(task["expected"]))
        return {"correct": ok, "extracted": got, "detail": f"expected {task['expected']}"}
    if g == "choice":
        line = extract_answer_line(response)
        cand = _norm(line) if line is not None else _norm(response)
        accept = [a.lower() for a in task["accept"]]
        words = [w.strip(string.punctuation) for w in cand.split()]
        ok = cand in accept or (bool(words) and words[0] in accept)
        return {"correct": bool(ok), "extracted": cand, "detail": f"accept {task['accept']}"}
    if g == "json_fields":
        obj = extract_json(response)
        if not isinstance(obj, dict):
            return {"correct": False, "extracted": None, "detail": "no JSON object found"}
        bad = [k for k, v in task["expected"].items() if k not in obj or not _values_equal(obj[k], v)]
        return {"correct": not bad, "extracted": obj, "detail": f"mismatched keys: {bad}" if bad else "all fields match"}
    if g == "rules":
        failed = [r["type"] for r in task["rules"] if not _check_rule(r, response)]
        return {"correct": not failed, "extracted": response.strip()[:200],
                "detail": f"failed rules: {failed}" if failed else "all rules pass"}
    raise ValueError(f"unknown grader {g}")
