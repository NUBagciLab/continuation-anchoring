"""Reading a final answer out of a model's reply.

`strict_answer` accepts only a last line of the form `Answer: <answer>`. `flexible_answer` also accepts the other explicit
ways in which models end a reply; it never looks at the gold answer, and an unclear reply stays unresolved.
"""
from __future__ import annotations

import calendar
import re
import unicodedata
from decimal import Decimal, InvalidOperation


def canonical_answer(value: str) -> str:
    """One spelling per answer: plain decimals without units, full month names, `2018 q1` for quarters."""
    value = unicodedata.normalize("NFKC", str(value)).strip()
    if value.startswith("**") and value.endswith("**"):
        value = value[2:-2].strip()
    value = value.rstrip(".").strip()
    numeric = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)(?:\s*(?:%|percent|percentage points))?", value, re.I)
    if numeric:
        return str(Decimal(numeric.group(1)).normalize())
    value = re.sub(r"\s+", " ", value).casefold()
    quarter = re.fullmatch(r"(\d{4})\s*q\s*([1-4])", value)
    if quarter:
        return f"{quarter.group(1)} q{quarter.group(2)}"
    for i in range(1, 13):
        if value in (calendar.month_name[i].casefold(), calendar.month_abbr[i].casefold()):
            return calendar.month_name[i].casefold()
    return value


def strict_answer(raw: str) -> str | None:
    """The answer on a final `Answer:` line, or None."""
    lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    match = re.fullmatch(r"(?:\*\*)?Answer(?:\*\*)?\s*:\s*(.+)", lines[-1], re.I) if lines else None
    try:
        return canonical_answer(match.group(1)) if match else None
    except InvalidOperation:
        return None


def _clean(value: str) -> str:
    return value.strip().replace("**", "").strip(" \t\n\r`\"'$").rstrip(".").strip()


def answer_token(value: str, task: str, labels: list[str]) -> str | None:
    value = _clean(value)
    normalized = canonical_answer(value)
    if task in ("comparison", "ranking"):
        return normalized if normalized in {canonical_answer(label) for label in labels} else None
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?(?:\s*(?:%|percent|percentage points))?", value, re.I):
        return normalized
    return None


def flexible_answer(raw: str, task: str, labels: list[str]) -> dict:
    """The reply's explicit final answer and how it was stated.

    The last `Answer` cue takes priority, even if it contradicts an earlier conclusion.
    """
    if strict_answer(raw) is not None:
        token = answer_token(str(raw.strip().splitlines()[-1]).split(":", 1)[-1], task, labels)
        if token is not None:
            return {"answer": token, "mode": "strict_line"}
        return {"answer": None, "mode": "wrong_answer_type" if task in ("comparison", "ranking") else "unresolved"}
    text = raw.strip().replace("**", "")
    cues = list(re.finditer(r"(?:\b(?:final|corrected)\s+)?\banswer\s*(?::|is\b)", text, re.I))
    if cues:
        token = answer_token(text[cues[-1].end():], task, labels)
        return {"answer": token, "mode": "inline_answer" if token is not None else "unresolved_explicit_answer"}
    tags = list(re.finditer(r"<answer>\s*(.*?)\s*</answer>", text, re.I | re.S))
    if tags and not text[tags[-1].end():].strip():
        token = answer_token(tags[-1].group(1), task, labels)
        return {"answer": token, "mode": "answer_tag" if token is not None else "unresolved"}
    boxes = list(re.finditer(r"\\boxed\{([^{}]+)\}", text))
    if boxes and not text[boxes[-1].end():].strip(" .\n$"):
        token = answer_token(boxes[-1].group(1), task, labels)
        return {"answer": token, "mode": "boxed_answer" if token is not None else "unresolved"}
    token = answer_token(text, task, labels)
    if token is not None:
        return {"answer": token, "mode": "bare_answer"}
    # Only a conclusion that ends the reply counts, not a number from a list of readings earlier in it.
    if task == "ranking":
        pattern = r"(?:the\s+)?(?:period\s+with\s+the\s+)?second[- ](?:highest(?:\s+percentage)?|largest(?:\s+(?:share|percentage))?)\s+is\s+([^\n]+)$"
    elif task == "comparison":
        pattern = r"([^\n.!?]+?)\s+has\s+(?:the\s+)?(?:larger|greater|higher)\s+(?:percentage|share)\s*\.?$"
    else:
        pattern = r"(?:the\s+)?(?:total|sum|difference|combined\s+share)\s+is\s+([^\n]+)$"
    match = re.search(pattern, text, re.I)
    if match:
        token = answer_token(match.group(1), task, labels)
        if token is not None:
            return {"answer": token, "mode": "terminal_task_statement"}
    return {"answer": None, "mode": "unresolved"}


def label_pattern(label: str) -> str:
    """Regular expression for a period label, with month abbreviations and `2018Q1`."""
    for month in range(1, 13):
        if label.casefold() == calendar.month_name[month].casefold():
            return "(?:" + re.escape(calendar.month_name[month]) + "|" + re.escape(calendar.month_abbr[month]) + r"\.?)"
    quarter = re.fullmatch(r"(\d{4})\s+Q([1-4])", label, re.I)
    if quarter:
        return quarter.group(1) + r"\s*Q\s*" + quarter.group(2)
    return re.escape(label)


def prose_values(raw: str, labels: list[str]) -> dict:
    """Values that running text binds to each period."""
    text = raw.replace("**", "")
    mapping, conflicts = {}, []
    for label in labels:
        pattern = r"(?<![\w])" + label_pattern(label) + r"\s*(?:=|:|\(|\bis\b|\bhas\b|\bwith\b|\bshows\b)\s*([+-]?\d+(?:\.\d+)?)\s*%?"
        values = {float(m.group(1)) for m in re.finditer(pattern, text, re.I)}
        if len(values) == 1:
            mapping[canonical_answer(label)] = values.pop()
        elif len(values) > 1:
            conflicts.append(canonical_answer(label))
    return {"mapping": mapping, "conflicting_labels": conflicts}
