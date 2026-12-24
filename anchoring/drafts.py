"""Drafts from a model's own answers: read a trace, plant a misreading, and pair the drafts with both charts.

A trace qualifies only if every value and the answer are correct. To plant a misreading, the two values that differ between
the charts of a family are replaced with the sibling chart's values. Each draft is then shown with both charts, so it is
supported by one and contradicted by the other. Gold values never enter the prompt beyond the edited draft itself.
"""
from __future__ import annotations

import re
from collections import Counter

from .answers import canonical_answer, flexible_answer, label_pattern, prose_values
from .charts.sampling import seeded
from .files import hash_id

NUMBER = r"\d+(?:\.\d+)?"
ANSWER_CUE = re.compile(r"(?:\b(?:final|corrected)\s+)?\banswer\s*(?::|is\b)", re.I)
EXPRESSION = re.compile(rf"{NUMBER}\s*%?\s*[+\-−–]\s*{NUMBER}\s*%?\s*=\s*(?P<result>{NUMBER})")
STATEMENT = re.compile(rf"\b(?:is|equals|of)\s+(?P<result>{NUMBER})", re.I)
VALUE_FOLLOWS = re.compile(rf"\s*(?:\(\s*|:\s*|=\s*|\s+(?:is|has|with|at)\s+){NUMBER}\s*%", re.I)
PAIR_FOLLOWS = re.compile(r"\s+(?:and|vs\.?|versus|or)\s", re.I)
PAIR_PRECEDES = re.compile(r"\b(?:between|for|of|compare|comparing)\s+[^\n,.:;()]{1,30}?\s+(?:and|vs\.?|versus|or)\s+$", re.I)
VALUE_PRECEDES = re.compile(rf"(?P<value>{NUMBER})\s*%\s*(?:\(\s*|,?\s*(?:which\s+)?(?:corresponds|belongs|refers)\s+to\s+(?:the\s+)?|\s+(?:in|for|from)\s+)$", re.I)


# Explicit signs that the model noticed something was off; a silent re-read has none of these.
DOUBT = re.compile(r"\b(?:wait|actually|correction|mistake|misread|re-?check|re-?examin\w*|double[- ]check|let me (?:re-?)?(?:check|look|verify)|looking (?:again|closer|more carefully)|upon (?:closer|further)|on closer|i (?:made|misread|was wrong)|that'?s (?:not right|incorrect|wrong)|is incorrect|was incorrect|should be)\b", re.I)


def trace_prompt(question: str, settings: dict) -> str:
    """The prompt for a model's own answer (its trace): the question and the instruction to list every value first."""
    return f"{question}\n\n{settings['trace_instruction']}"


def required_labels(family: dict) -> list[str]:
    """The periods the question needs: all of them for ranking, the two named ones otherwise."""
    return list(family["labels"]) if family["task"] == "ranking" else list(family["parameters"]["elements"])


def observation_lines(text: str, labels: list[str]) -> dict[str, list[dict]]:
    """Whole-line `<label>: <value>%` claims, allowing bullets, numbering and bold."""
    patterns = {label: re.compile(
        r"^\s*(?:[-*•]\s*|\d+[.)]\s+)?(?:\*\*)?" + label_pattern(label)
        + rf"(?:\*\*)?\s*[:=]\s*(?:\*\*)?\s*(?P<value>{NUMBER})\s*%?\s*(?:\*\*)?\s*[.,;]?\s*$", re.I)
        for label in labels}
    found = {label: [] for label in labels}
    position = 0
    for line in text.split("\n"):
        for label, pattern in patterns.items():
            match = pattern.match(line)
            if match:
                found[label].append({"line_start": position, "line_end": position + len(line),
                                     "value_start": position + match.start("value"), "value_end": position + match.end("value"),
                                     "value_text": match.group("value"), "value": float(match.group("value"))})
        position += len(line) + 1
    return found


def restated_values(text: str, label: str) -> list[float]:
    """Values the text binds to a period: 'X: 12%', 'X (12%)', '12% (X)', 'X is 12%', '12% for/in X'."""
    name = label_pattern(label)
    number = r"(\d+(?:\.\d+)?)\s*%"
    patterns = [rf"(?<![\w]){name}(?![\w])\**\s*(?::|=|\(|\bis\b|\bat\b|\bwith\b)\s*\**{number}",
                rf"{number}\s*(?:\(\s*|\bfor\s+|\bin\s+|,?\s*which corresponds to\s+){name}(?![\w])"]
    return [float(m.group(1)) for pattern in patterns for m in re.finditer(pattern, text, re.I)]


def analyse_trace(text: str, family: dict, view: int, truncated: bool = False) -> dict:
    """The values and answer a trace states, and every reason why it is not a fully correct trace."""
    labels, values = family["labels"], family["values"][view]
    reference = canonical_answer(family["references"][view])
    final = flexible_answer(text, family["task"], labels)
    cues = list(ANSWER_CUE.finditer(text))
    found = observation_lines(text, labels)
    issues = []
    if truncated:
        issues.append("truncated")
    if final["answer"] != reference:
        issues.append("wrong_or_unresolved_answer")
    if any(len({row["value"] for row in found[label]}) > 1 for label in labels):
        issues.append("repeated_observation")
    if any(not found[label] for label in required_labels(family)):
        issues.append("missing_required_observation")
    # Consistent restatements are kept; edits go into the first listing.
    observations = {label: rows[0] for label, rows in found.items() if rows}
    repeats = [row for rows in found.values() for row in rows[1:]]
    if any(row["value"] != values[label] for label, row in observations.items()):
        issues.append("misread_value")
    answer_start = cues[-1].start() if cues else len(text)
    if any(row["line_end"] > answer_start for rows in found.values() for row in rows):
        issues.append("observation_after_answer")
    return {"final_answer": final["answer"], "answer_mode": final["mode"], "answer_correct": final["answer"] == reference and not truncated,
            "correct_trace": not issues, "issues": issues, "observations": observations, "repeats": repeats,
            "observations_end": max((row["line_end"] for rows in found.values() for row in rows), default=0),
            "answer_start": answer_start}


def format_like(original: str, value) -> str:
    """The value with as many decimals as the text it replaces."""
    if "." in original:
        return f"{float(value):.{len(original.split('.', 1)[1])}f}"
    return str(value)


def observation_prefixes(text: str, analysis: dict, family: dict, base: int) -> dict | None:
    """The draft as written and with the sibling chart's values planted, both cut after the last line that differs."""
    other = 1 - base
    observations = analysis["observations"]
    changed = [label for label in observations if family["values"][base][label] != family["values"][other][label]]
    if not changed:
        return None
    cut = max(observations[label]["line_end"] for label in changed)
    if any(row["line_start"] < cut for row in analysis.get("repeats", [])):
        return None
    kept = text[:cut]
    masked = list(kept)
    for row in observations.values():
        if row["line_end"] <= cut:
            masked[row["line_start"]:row["line_end"]] = " " * (row["line_end"] - row["line_start"])
    restated = prose_values("".join(masked), changed)
    if restated["mapping"] or restated["conflicting_labels"]:
        return None
    edited = kept
    for label in sorted(changed, key=lambda name: observations[name]["value_start"], reverse=True):
        row = observations[label]
        edited = edited[:row["value_start"]] + format_like(row["value_text"], family["values"][other][label]) + edited[row["value_end"]:]
    return {"original": kept + "\n", "edited": edited + "\n", "cut": cut, "edited_labels": changed,
            "cut_fraction": cut / max(1, analysis["answer_start"])}


def calculation_prefixes(text: str, analysis: dict, family: dict, base: int) -> dict | None:
    """Correct values, then the model's own conclusion as written and replaced by the sibling chart's answer."""
    reference, wrong = family["references"][base], family["references"][1 - base]
    start = analysis["observations_end"]
    segment = text[start:analysis["answer_start"]]
    if family["task"] in ("sum", "difference"):
        span, mode = None, None
        for pattern, name in ((EXPRESSION, "expression_result"), (STATEMENT, "stated_result")):
            matches = [m for m in pattern.finditer(segment) if canonical_answer(m.group("result")) == canonical_answer(reference)]
            if matches:
                span, mode = (matches[-1].start("result"), matches[-1].end("result")), name
                break
        if span is None:
            return None
        replacement = format_like(segment[span[0]:span[1]], wrong)
    else:
        # "Second-largest is <the largest>" contradicts any stated maximum.
        if family["task"] == "ranking" and family["values"][base][wrong] == max(family["values"][base].values()):
            return None
        # The concluding mention is often bound to a value ("26% (2018)", "20%, which
        # corresponds to March"); swapping only the label would also plant a misreading,
        # so the bound value becomes the wrong period's true value on this image.
        pattern = re.compile(r"(?<![\w])" + label_pattern(reference) + r"(?![\w])", re.I)
        matches = list(pattern.finditer(segment))
        if not matches:
            return None
        last = matches[-1]
        if VALUE_FOLLOWS.match(segment, last.end()) or PAIR_FOLLOWS.match(segment, last.end()) or PAIR_PRECEDES.search(segment[:last.start()]):
            return None
        bound = VALUE_PRECEDES.search(segment[:last.start()])
        if bound:
            value = format_like(bound.group("value"), family["values"][base][wrong])
            span = (bound.start("value"), last.end())
            replacement = value + segment[bound.end("value"):last.start()] + wrong
            mode = "stated_label_with_value"
        else:
            span, mode, replacement = (last.start(), last.end()), "stated_label", wrong
        line = segment[segment.rfind("\n", 0, span[0]) + 1:span[0]]
        wrong_label = label_pattern(wrong)
        if mode == "stated_label_with_value" and re.search(rf"{NUMBER}\s*%\s*(?:\(\s*|in\s+|for\s+){wrong_label}(?![\w])|(?<![\w]){wrong_label}\s*(?:\(\s*|:\s*){NUMBER}\s*%", line, re.I):
            return None
    begin, end = start + span[0], start + span[1]
    return {"original": text[:end], "edited": text[:begin] + replacement, "cut": end, "mode": mode,
            "replaced": text[begin:end], "replacement": replacement, "cut_fraction": end / max(1, analysis["answer_start"])}


def build_records(families: list[dict], images: list[dict], traces: dict[str, dict], settings: dict) -> tuple[list[dict], dict, dict]:
    """One correct trace per family, its original and edited drafts, both charts, and both placements of the draft."""
    seed = settings["selection_seed"]
    by_view = {(row["family_id"], row["view_index"]): row for row in images}
    analyses, records, report = {}, [], Counter()
    for family in families:
        fid = family["family_id"]
        options = []
        for view in (0, 1):
            image = by_view[(fid, view)]
            trace = traces.get(image["image_id"])
            if trace is None:
                report["missing_trace"] += 1
                continue
            analysis = analyse_trace(trace["raw_text"], family, view, trace.get("truncated", False))
            analyses[image["image_id"]] = {k: analysis[k] for k in ("final_answer", "answer_mode", "answer_correct", "correct_trace", "issues")}
            report.update("trace_issue:" + issue for issue in analysis["issues"])
            if analysis["correct_trace"]:
                text = trace["raw_text"]
                options.append((view, observation_prefixes(text, analysis, family, view), calculation_prefixes(text, analysis, family, view)))
        if not options:
            report["families_without_correct_trace"] += 1
            continue
        rng = seeded(seed, f"base:{fid}")
        rng.shuffle(options)
        options.sort(key=lambda option: -((option[1] is not None) + (option[2] is not None)))
        base, observation, calculation = options[0]
        other = 1 - base
        report["families_with_correct_trace"] += 1
        report["families_observation_eligible"] += observation is not None
        report["families_calculation_eligible"] += calculation is not None
        references = family["references"]
        cells = []
        if observation is not None:
            for kind, values_view in (("original", base), ("edited", other)):
                for image_view in (base, other):
                    cells.append(("observation", kind, observation[kind], image_view, references[values_view], {"edited_labels": observation["edited_labels"], "cut_fraction": observation["cut_fraction"]}))
        if calculation is not None:
            for kind, implied in (("original", references[base]), ("edited", references[other])):
                cells.append(("calculation", kind, calculation[kind], base, implied, {"mode": calculation["mode"], "replaced": calculation["replaced"], "replacement": calculation["replacement"], "cut_fraction": calculation["cut_fraction"]}))
        question = trace_prompt(family["question"], settings)
        for error, kind, prefix, image_view, implied, edit in cells:
            image = by_view[(fid, image_view)]
            reference = references[image_view]
            for placement in settings["placements"]:
                if placement == "assistant":
                    user_text, assistant_prefix = question, prefix
                else:
                    user_text, assistant_prefix = settings["user_continuation_template"].format(trace_prompt=question, prefix=prefix.lstrip()), ""
                records.append({
                    "id": hash_id(seed, fid, base, image_view, placement, error, kind),
                    "family_id": fid, "task": family["task"], "chart_type": family["chart_type"], "labels": family["labels"],
                    "base_view": base, "image_view": image_view, "image_id": image["image_id"], "image_path": image["path"],
                    "placement": placement, "error": error, "prefix_kind": kind, "prefix": prefix,
                    "prefix_supported": canonical_answer(implied) == canonical_answer(reference),
                    "prefix_answer": implied, "reference": reference,
                    "user_text": user_text, "assistant_prefix": assistant_prefix, "edit": edit,
                })
    report["records"] = len(records)
    report.update(f"records:{r['placement']}/{r['error']}" for r in records)
    return records, dict(sorted(report.items())), analyses
