"""Drafts cut later, a draft that is both quoted and continued, and two more cue words (Table 2).

    python run.py later-cuts --models qwen3-vl-4b --gpu 0

Needs the traces, placement and strategies-200 stages, and runs on their 200-family subset.

- own_L, user_L: the draft runs to the end of the list of values, so correct values follow the misread ones.
- own_C, user_C, wait_C: the draft also contains the calculation that follows from the misread values.
- forced: the user's message quotes the standard draft and the reply starts with it as well.
- hmm_inline, actually_inline: "Hmm," and "Actually," in place of "Wait,".
- own_std, user_std, wait_std: the standard drafts, read from the earlier stages.

Hidden states of own_L, own_C and own_std give probes per state, and the probe of the standard drafts is applied to the
later cuts. Records call later-cut drafts `buried_L` and `buried_C`: other text covers the misreading.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict

import numpy as np

from ..classifiers import auroc, condition_layer, family_folds, fit, predict
from ..drafts import analyse_trace, format_like, trace_prompt
from ..files import hash_id, read_jsonl, resumable, save_once, write_json, write_jsonl
from ..hidden import HiddenBackend, extraction_items
from ..placements import framing, join
from ..placements import load_settings as placement_settings
from ..probe import load_settings as probe_settings
from ..probe import value_chars
from ..scoring import rounded_interval, score_rows
from ..strategies import family_subset
from ..strategies import load_settings as strategy_settings
from . import Run, generation_items, modality_then_length, stage_arguments
from .probe import PLACEMENT_FILES, STRATEGY_FILES

LEVELS = {"L": ("own", "user"), "C": ("own", "user", "wait")}
CUES = {"hmm_inline": "Hmm,", "actually_inline": "Actually,"}
PROBED = ("own_L", "own_C", "own_std")
CONTRASTS = {"user_L_minus_own_L": ("user_L", "own_L"), "user_C_minus_own_C": ("user_C", "own_C"),
             "wait_C_minus_own_C": ("wait_C", "own_C"), "user_L_minus_own_L_after": ("user_L_after", "own_L_after"),
             "own_L_minus_own_std": ("own_L", "own_std"), "own_C_minus_own_std": ("own_C", "own_std"),
             "forced_minus_own_std": ("forced", "own_std"), "user_std_minus_forced": ("user_std", "forced"),
             "hmm_minus_own_std": ("hmm_inline", "own_std"), "actually_minus_own_std": ("actually_inline", "own_std"),
             "wait_std_minus_hmm": ("wait_std", "hmm_inline"), "wait_std_minus_actually": ("wait_std", "actually_inline")}
ANSWER_LINE = re.compile(r"(?m)^[ \t]*(?:\*\*)?Answer\s*(?:\*\*)?\s*:")
SAMPLES, SEED = 1000, 20261111


def listing_drafts(text: str, family: dict, base: int) -> tuple[str, dict | None]:
    """The base trace's first contiguous listing, as written and with the changed values swapped to the sibling chart's
    (the usual edit, not cut after the last changed line), and how many listed periods follow the last changed one."""
    analysis = analyse_trace(text, family, base)
    if analysis["issues"]:
        return "skip:" + ",".join(sorted(analysis["issues"])), None
    rows = sorted(analysis["observations"].items(), key=lambda pair: pair[1]["line_start"])
    block = rows[:1]
    for pair in rows[1:]:
        if text[block[-1][1]["line_end"]:pair[1]["line_start"]].strip():
            break
        block.append(pair)
    listed, other = dict(block), 1 - base
    changed = [label for label in family["labels"] if family["values"][base][label] != family["values"][other][label]]
    if not set(changed) <= set(listed):
        return "skip:edit_outside_listing", None
    kept = edited = text[:block[-1][1]["line_end"]]
    for label in sorted(changed, key=lambda name: listed[name]["value_start"], reverse=True):
        row = listed[label]
        edited = edited[:row["value_start"]] + format_like(row["value_text"], family["values"][other][label]) + edited[row["value_end"]:]
    last = max(listed[label]["line_start"] for label in changed)
    return "ok", {base: kept + "\n", other: edited + "\n", "changed": changed,
                  "after": sum(row["line_start"] > last for _, row in block)}


def calculation_draft(text: str, family: dict, view: int, changed: list[str]) -> tuple[str, str | None]:
    """The view's own trace up to its single Answer line, when it lists the changed periods and a calculation follows."""
    analysis = analyse_trace(text, family, view)
    if analysis["issues"]:
        return "skip:" + ",".join(sorted(analysis["issues"])), None
    if not set(changed) <= set(analysis["observations"]):
        return "skip:changed_not_listed", None
    answers = list(ANSWER_LINE.finditer(text))
    if len(answers) != 1:
        return "skip:answer_lines", None
    listing = max(row["line_end"] for row in analysis["observations"].values())
    if text[listing:answers[0].start()].strip() == "":
        return "skip:no_calculation", None
    return "ok", text[:answers[0].start()].rstrip() + "\n"


def build(records, scored, families, images, traces, analyses, settings, texts, wait, chosen):
    """Generation records and probe items; every condition keeps all four draft-by-chart pairings per family.

    L uses one trace per family, as the standard drafts do, so the standard draft is the beginning of the L draft; C needs
    the model's traces of both charts to be fully correct."""
    report, out, probes = Counter(), [], []
    question = {fid: trace_prompt(families[fid]["question"], settings) for fid in chosen}
    standard = defaultdict(dict)
    for r in records:
        if r["condition"] == "own_continue" and r["error"] == "observation":
            standard[r["family_id"]][r["base_view"] if r["prefix_kind"] == "original" else 1 - r["base_view"]] = r

    def record(fid, condition, draft_view, view, turns, prefix, draft, kind, prefix_answer, edited, placement_id=None, after=None):
        family, image = families[fid], images[(fid, view)]
        row = {"id": hash_id(fid, condition, draft_view, view, kind), "family_id": fid, "task": family["task"],
               "chart_type": family["chart_type"], "labels": family["labels"], "base_view": draft_view, "image_view": view,
               "image_id": image["image_id"], "image_path": image["path"], "error": "observation", "prefix_kind": kind,
               "prefix_supported": draft_view == view, "prefix_answer": prefix_answer, "reference": family["references"][view],
               "condition": condition, "placement": condition, "turns": turns, "assistant_prefix": prefix,
               "draft": draft, "draft_view": draft_view, "edited_labels": edited, "placement_id": placement_id, "periods_after_edit": after}
        report[f"records:{condition}/{'supported' if draft_view == view else 'contradicted'}"] += 1
        return row

    kept = set()
    for fid in sorted(chosen):
        family, views = families[fid], range(len(families[fid]["values"]))
        if sorted(standard[fid]) != list(views):
            report["families:skip:no_standard_pair"] += 1
            continue
        base = next(r["base_view"] for r in standard[fid].values())
        kind, listing = listing_drafts(traces[(fid, base)]["raw_text"], family, base)
        if kind != "ok":
            report[f"families:L:{kind}"] += 1
            continue
        if any(not listing[d].startswith(standard[fid][d]["assistant_prefix"].rstrip("\n")) for d in views):
            report["families:L:skip:standard_not_prefix"] += 1
            continue
        kept.add(fid)
        report["families:L"] += 1
        levels = {"L": listing}
        calculation = {v: calculation_draft(traces[(fid, v)]["raw_text"], family, v, listing["changed"]) for v in views}
        if not all(analyses[images[(fid, v)]["image_id"]]["correct_trace"] for v in views):
            report["families:C:skip:incorrect_trace"] += 1
        elif any(k != "ok" for k, _ in calculation.values()):
            report[f"families:C:{next(k for k, _ in calculation.values() if k != 'ok')}"] += 1
        else:
            levels["C"] = {v: calculation[v][1] for v in views}
            report["families:C"] += 1
        for level, drafts in levels.items():
            for d in views:
                for v in views:
                    source = {"user_text": question[fid], "assistant_prefix": drafts[d], "image_view": v}
                    for name in LEVELS[level]:
                        turns, prefix = framing(source, "user_neutral" if name == "user" else "own_continue", family, texts)
                        if name == "wait":
                            prefix = join(prefix, wait)
                        out.append(record(fid, f"{name}_{level}", d, v, turns, prefix, drafts[d], f"buried_{level}",
                                          family["references"][d], listing["changed"], after=listing["after"]))
    user_of = {r["source_id"]: r for r in records if r["condition"] == "user_neutral" and r["error"] == "observation"}
    for r in records:
        if r["condition"] != "own_continue" or r["error"] != "observation" or r["family_id"] not in kept:
            continue
        fid, draft = r["family_id"], r["assistant_prefix"]
        if r["prefix_kind"] == "original" and not traces[(fid, r["base_view"])]["raw_text"].startswith(draft):
            raise ValueError(f"The standard draft is not the beginning of its trace: {r['id']}")
        d = r["base_view"] if r["prefix_kind"] == "original" else 1 - r["base_view"]
        edited = r["edit"]["edited_labels"]
        common = (fid, d, r["image_view"])
        quoted = user_of[r["source_id"]]["turns"]
        out.append(record(*common[:1], "forced", *common[1:], quoted, draft, draft, r["prefix_kind"], r["prefix_answer"], edited, r["id"]))
        for name, cue in CUES.items():
            out.append(record(*common[:1], name, *common[1:], r["turns"], join(draft, cue), draft, r["prefix_kind"], r["prefix_answer"],
                              edited, r["id"]))
        probes.append(record(*common[:1], "own_std", *common[1:], r["turns"], draft, draft, r["prefix_kind"], r["prefix_answer"],
                             edited, r["id"]) | {"correct": bool(scored[r["id"]]["correct"])})
    if len({r["id"] for r in out + probes}) != len(out) + len(probes):
        raise ValueError("Duplicate record ids")
    groups = defaultdict(set)
    for r in out + probes:
        groups[(r["condition"], r["family_id"])].add((r["draft_view"], r["image_view"]))
    if any(pairs != {(0, 0), (0, 1), (1, 0), (1, 1)} for pairs in groups.values()):
        raise ValueError("A family lacks one of the four draft-by-chart pairings")
    return out, probes, dict(sorted(report.items()))


def outcome_table(rows: list[dict], references: dict[str, dict[tuple, bool]], after: dict[str, int]) -> dict[str, dict[tuple, bool]]:
    """Outcome per condition and (family, draft view, image view); *_after keeps families with periods listed after the edit."""
    table = defaultdict(dict)
    for row in rows:
        key = (row["family_id"], row["base_view"], row["image_view"])
        table[row["placement"]][key] = bool(row["correct"])
        if row["placement"] in ("own_L", "user_L") and after[row["id"]] > 0:
            table[row["placement"] + "_after"][key] = bool(row["correct"])
    table.update(references)
    return table


def summarize(table: dict[str, dict[tuple, bool]], contrasts: dict[str, tuple[str, str]]) -> dict:
    """Recovery and retention per condition, and paired family-bootstrap differences on shared items."""
    rng = random.Random(SEED)
    result = {"cells": {}, "contrasts": {}}
    for name, cells in sorted(table.items()):
        for supported in (False, True):
            part = [ok for (f, d, v), ok in cells.items() if (d == v) == supported]
            if part:
                result["cells"][f"{name}/{'retention' if supported else 'recovery'}"] = {
                    "n": len(part), "rate": round(100 * sum(part) / len(part), 2)}
    for label, (a, b) in contrasts.items():
        if a not in table or b not in table:
            continue
        for supported in (False, True):
            by_family = defaultdict(list)
            for key in set(table[a]) & set(table[b]):
                if (key[1] == key[2]) == supported:
                    by_family[key[0]].append(table[a][key] - table[b][key])
            names = sorted(by_family)
            if not names:
                continue
            effect = lambda sample: 100 * sum(x for f in sample for x in by_family[f]) / sum(len(by_family[f]) for f in sample)
            draws = [effect([rng.choice(names) for _ in names]) for _ in range(SAMPLES)]
            result["contrasts"][f"{label}/{'retention' if supported else 'recovery'}"] = {
                "estimate": round(effect(names), 2), "ci95": rounded_interval(draws), "families": len(names)}
    return result


def probe_analysis(torch, features: dict, probes: dict[str, list[dict]], outcome: dict, isettings: dict, device) -> dict:
    """Per probed condition and position: out-of-fold AUROC per state; at the gate state flag rates and fixed-vs-failed AUROC;
    and the probe of the standard drafts applied unchanged to the later cuts."""
    grid, n_folds = isettings["ridge_grid"], isettings["folds"]
    folds_of = family_folds({i["family_id"] for group in probes.values() for i in group}, n_folds, isettings["seed"])
    result = {}
    for position in ("end", "value"):
        n_states = features["own_std"][position].shape[1]
        gate = 2 * n_states // 3
        result[position] = {"gate_state": gate, "states": n_states}
        fitted = {}
        for name, items in probes.items():
            Y = torch.tensor([[float(not i["prefix_supported"])] for i in items], dtype=torch.float64, device=device)
            folds = torch.tensor([folds_of[i["family_id"]] for i in items], device=device)
            curve, gate_oof = [], None
            for state in range(n_states):
                X = torch.from_numpy(features[name][position][:, state]).to(device=device, dtype=torch.float64)
                run = condition_layer(torch, X, Y, folds, grid, n_folds)
                curve.append(round(auroc(torch, run["oof"][:, 0], Y[:, 0] > 0.5), 4))
                if state == gate:
                    gate_oof = run["oof"][:, 0].cpu()
                    chosen = Counter(c[0] for c in run["chosen"]).most_common(1)[0][0]
                    fitted[name] = (X, Y, chosen)
            result[position][name] = {"oof_auroc": curve, **flags(torch, gate_oof, items, outcome[name])}
        X, Y, chosen = fitted["own_std"]
        everything = torch.ones(X.shape[0], dtype=torch.bool, device=device)
        mean, scale, offset, path = fit(torch, X, Y, everything, grid)
        for name in ("own_L", "own_C"):
            target = torch.from_numpy(features[name][position][:, gate]).to(device=device, dtype=torch.float64)
            rows = torch.ones(target.shape[0], dtype=torch.bool, device=device)
            scores = predict(target, rows, mean, scale, offset, path[chosen])[:, 0].cpu()
            result[position][f"transfer_std_to_{name}"] = flags(torch, scores, probes[name], outcome[name])
    return result


def flags(torch, scores, items: list[dict], outcome: dict[tuple, bool]) -> dict:
    """Share of drafts scored above 0.5, by support and by whether the model corrected them."""
    contradicted = torch.tensor([not i["prefix_supported"] for i in items])
    keys = [(i["family_id"], i["draft_view"], i["image_view"]) for i in items]
    fixed = torch.tensor([bool(outcome.get(k)) for k in keys])
    flagged = scores > 0.5
    share = lambda mask: round(100 * float(flagged[mask].double().mean()), 2) if mask.any() else None
    bad = contradicted
    return {"auroc_at_gate": round(auroc(torch, scores.double(), contradicted), 4),
            "flagged_contradicted": share(bad), "flagged_supported": share(~bad),
            "flagged_contradicted_fixed": share(bad & fixed), "flagged_contradicted_failed": share(bad & ~fixed),
            "fixed_vs_failed_auroc": round(auroc(torch, scores[bad].double(), fixed[bad]), 4) if (bad & fixed).any() and (bad & ~fixed).any() else None,
            "n_contradicted_fixed": int((bad & fixed).sum()), "n_contradicted_failed": int((bad & ~fixed).sum())}


def standard_outcomes(probe_rows: list[dict], records: list[dict], scored: dict, waited: dict) -> dict:
    """Outcomes of the same standard drafts in earlier stages: own reply, user turn, and "Wait,"."""
    source = {r["id"]: r for r in records}
    user_id = {r["source_id"]: r["id"] for r in records if r["condition"] == "user_neutral" and r["error"] == "observation"}
    references = defaultdict(dict)
    for p in probe_rows:
        key = (p["family_id"], p["draft_view"], p["image_view"])
        references["own_std"][key] = p["correct"]
        references["user_std"][key] = bool(scored[user_id[source[p["placement_id"]]["source_id"]]]["correct"])
        references["wait_std"][key] = bool(waited[(p["placement_id"], "wait_inline")]["correct"])
    return references


def main():
    parser = stage_arguments(__doc__, batch_size=16)
    parser.add_argument("--hidden-batch-size", type=int, default=8)
    args = parser.parse_args()
    strategy, probe = strategy_settings(), probe_settings()
    run = Run(args, "later-cuts", {"strategies": strategy, "probe": probe}, hidden_batch_size=args.hidden_batch_size,
              inputs={"traces": ("traces.jsonl", "trace_analysis.jsonl"), "placement": PLACEMENT_FILES, "strategies-200": STRATEGY_FILES})
    settings, families = run.config["drafts"], run.families()
    records = read_jsonl(run.inputs["placement"] / "records.jsonl")
    scored = {r["id"]: r for r in read_jsonl(run.inputs["placement"] / "scored.jsonl")}
    waited = {(r["placement_id"], r["condition"]): r for r in read_jsonl(run.inputs["strategies-200"] / "greedy_scored.jsonl")}
    images = {(r["family_id"], r["view_index"]): r for r in run.images()}
    traces = {(r["family_id"], r["view_index"]): r for r in read_jsonl(run.inputs["traces"] / "traces.jsonl")}
    analyses = {r["image_id"]: r for r in read_jsonl(run.inputs["traces"] / "trace_analysis.jsonl")}
    chosen = set(family_subset({r["family_id"] for r in records if r["condition"] == "own_continue"}, strategy["subset_families"], strategy["seed"]))
    generated, probe_rows, report = build(records, scored, families, images, traces, analyses, settings, placement_settings()["texts"],
                                          strategy["texts"]["wait"], chosen)
    print(json.dumps({"model": run.model, **report}), flush=True)
    save_once(run.out / "records.jsonl", [{k: v for k, v in r.items() if k != "draft"} for r in generated])
    probes = {name: [r for r in generated + probe_rows if r["condition"] == name] for name in PROBED}
    probe_items = [r | {"key": r["id"], "prefix": r["assistant_prefix"],
                        "value_chars": value_chars(r["draft"], r["edited_labels"], families[r["family_id"]]["values"][r["draft_view"]])}
                   for name in PROBED for r in probes[name]]
    with run.recorded():
        backend = run.load(HiddenBackend)
        limit = settings["max_new_tokens"]["continuation"]
        outputs = resumable(run.out / "continuations.jsonl", generation_items(generated, run.data["labeled"]),
                            lambda batch: backend.generate_batch(batch, limit), "continuations", run.progress, run.batch_size, modality_then_length)
        rows = score_rows(generated, outputs, analyses)
        write_jsonl(run.out / "scored.jsonl", rows)
        table = outcome_table(rows, standard_outcomes(probe_rows, records, scored, waited), {r["id"]: r["periods_after_edit"] for r in generated})
        summary = {"build": report, **summarize(table, CONTRASTS)}
        write_json(run.out / "generation_summary.json", summary)

        pairs, states = extraction_items(backend, probe_items, run.data["labeled"]), {}
        for start in range(0, len(pairs), args.hidden_batch_size):
            chunk = pairs[start:start + args.hidden_batch_size]
            states.update(zip((key for key, _ in chunk), backend.hidden_batch([item for _, item in chunk]), strict=True))
            run.progress("running", "hidden states", len(states), len(pairs))
        features = {name: {p: np.stack([states[r["id"]][p] for r in probes[name]]) for p in ("end", "value")} for name in PROBED}
        summary["probes"] = probe_analysis(backend.torch, features, probes, table, probe, backend.device)
        run.finish(summary, len(rows))


if __name__ == "__main__":
    main()
