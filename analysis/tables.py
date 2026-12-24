"""The LaTeX tables of docs/supplement.pdf, computed only from the result summaries.

    python analysis/tables.py                       from results/, into docs/tables/
    python analysis/tables.py --results runs --out runs/tables      from a rerun
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import ALL, NAMES, NATURAL, QWEN, ROOT, WITH_PIXTRAL, read_json

RESULTS = ROOT / "results"
STEERING_GROUPS = [(["qwen3-vl-8b", "internvl3.5-8b", "qwen3-vl-4b"], "", "models of Table~5 of the paper"),
                   (["qwen2.5-vl-7b", "gemma-3-4b", "pixtral-12b"], "-b", "further models")]
MEDIATION_MODELS = ["qwen3-vl-8b", "qwen3-vl-4b", "qwen2.5-vl-7b", "internvl3.5-8b"]
PLACEMENTS = [("own_continue", "Own"), ("other_continue", "Other"), ("own_restart", "Restart"),
              ("other_restart", "Other restart"), ("user_neutral", "User"), ("noevidence_continue", "No image")]
STRATEGIES = [("own_continue", "Own"), ("sample_majority", "Majority of 8"), ("sample_pass_at_8", "Any of 8"),
              ("think_inline", "Think"), ("cue_generic", "Check"), ("wait_inline", "\\wait{}"), ("reflect_wait", "Reflect")]
TOKEN_KEYS = [("own_continue", "Own"), ("sample_continue", "8 samples"), ("think_inline", "Think"),
              ("cue_generic", "Check"), ("wait_inline", "\\wait{}"), ("reflect_wait", "Reflect")]
STEERED = [("none", "No intervention"), ("A", "$+v_A$ (contradiction)"), ("C", "$+v_C$ (recheck)"), ("C_perp_A", "$+v_{C\\perp A}$"),
           ("B", "$+v_B$ (outcome)"), ("minus_C", "$-v_C$"), ("next", "$+$``\\textit{Next,}'' direction"), ("random_0", "$+$random direction 1"),
           ("random_1", "$+$random direction 2"), ("gated_C", "$+v_C$, probe-gated")]
ABLATIONS = [("ablate_A_value", "$v_{A,\\mathrm{val}}$ ablated"), ("ablate_A_end", "$v_{A,\\mathrm{end}}$ ablated"),
             ("ablate_A", "both ablated"), ("ablate_random", "random plane ablated")]
MODES = {"last": "last token", "persistent": "last and generated tokens"}
NA = "--"


def load(*parts) -> dict | None:
    path = RESULTS.joinpath(*parts)
    return read_json(path) if path.is_file() else None


def number(x, signed=False, scale=100):
    text = f"{scale * x:+.1f}" if signed else f"{scale * x:.1f}"
    return text.replace("+", "$+$").replace("-", "$-$")


def pct(x, scale=100):
    return NA if x is None else number(x, scale=scale)


def ci(pair, scale=100):
    return f"{{\\scriptsize[{number(pair[0], scale=scale)}, {number(pair[1], scale=scale)}]}}"


def delta(entry, scale=100):
    return f"{number(entry['estimate'], signed=True, scale=scale)} {ci(entry['ci95'], scale)}" if entry else NA


def auc(entry):
    return f"{entry['auroc']:.3f} {{\\scriptsize[{entry['ci95'][0]:.3f}, {entry['ci95'][1]:.3f}]}}" if entry else NA


def table(caption, label, spec, header, rows, size="\\footnotesize"):
    body = "\n".join(" & ".join(row) + " \\\\" for row in rows)
    return (f"\\begin{{table}}[H]\n\\centering\n{size}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\begin{{adjustbox}}{{max width=\\linewidth}}\n"
            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{' & '.join(header)} \\\\\n\\midrule\n{body}\n"
            f"\\bottomrule\n\\end{{tabular}}\n\\end{{adjustbox}}\n\\end{{table}}\n")


# --- Section 3: draft positions -------------------------------------------------------------------------------------

def placement_tables():
    out = []
    for measure, word in (("recovery", "Recovery"), ("retention", "Retention")):
        rows = []
        for m in ALL:
            s = load("placement", m, "summary.json")
            cells, boot = s["generation"]["cells"], s["generation"]["family_bootstrap_95"]
            row = [NAMES[m], str(s["generation"]["families"])]
            for key, _ in PLACEMENTS:
                cell = f"{key}/observation"
                row.append(f"{pct(cells[cell][measure])} {ci(boot[f'{cell}/{measure}'])}")
            rows.append(row)
        drafts = "contradicted" if measure == "recovery" else "supported"
        out.append(table(f"{word} (\\%) of {drafts} drafts by draft position.", f"tab:placement-{measure}",
                         "@{}lr" + "r" * len(PLACEMENTS) + "@{}", ["Model", "Families"] + [n for _, n in PLACEMENTS], rows,
                         size="\\scriptsize"))
    stats = load("analysis", "placement_contrasts.json")
    rows = []
    for m in ALL:
        c = load("placement", m, "summary.json")["contrasts_correct"]
        p = stats.get(m, {}).get("contrasts", {})
        rows.append([NAMES[m], delta(c["contradicted/observation/user_minus_own"]),
                     delta(c["contradicted/observation/source_given_continue"]),
                     delta(p.get("boundary"), 1), delta(p.get("attribution"), 1), delta(p.get("role"), 1)])
    out.append(table("Differences in recovery between draft positions (percentage points).", "tab:gap", "@{}lrrrrr@{}",
                     ["Model", "User $-$ own", "Other $-$ own", "Restart $-$ own", "Other restart $-$ restart",
                      "User $-$ restart"], rows,
                     size="\\scriptsize"))
    return out


def subset_tables():
    """The 200-family subset (paper Table 3): later cuts, forced, and other cues."""
    cols = [("own_std", "Own"), ("user_std", "User"), ("forced", "Forced"), ("own_L", "Own (L)"), ("user_L", "User (L)"),
            ("own_C", "Own (C)"), ("user_C", "User (C)"), ("wait_C", "\\wait{} (C)"), ("hmm_inline", "Hmm"),
            ("actually_inline", "Actually"), ("wait_std", "\\wait{}")]
    out = []
    for measure, word in (("recovery", "Recovery"), ("retention", "Retention")):
        rows = []
        for m in QWEN:
            cells = load("later-cuts", m, "summary.json")["cells"]
            row = [NAMES[m]]
            for key, _ in cols:
                cell = cells.get(f"{key}/{measure}")
                row.append(f"{cell['rate']:.1f}" if cell else NA)
            rows.append(row)
        drafts = "contradicted" if measure == "recovery" else "supported"
        out.append(table(f"{word} (\\%) of {drafts} drafts on the 200-family subset.",
                         f"tab:subset-{measure}", "@{}l" + "r" * len(cols) + "@{}",
                         ["Model"] + [n for _, n in cols], rows, size="\\scriptsize"))
    keys = [("user_std_minus_forced", "User $-$ forced"), ("forced_minus_own_std", "Forced $-$ own"),
            ("own_L_minus_own_std", "Own (L) $-$ own"), ("own_C_minus_own_std", "Own (C) $-$ own"),
            ("wait_C_minus_own_C", "\\wait{} (C) $-$ own (C)"), ("wait_std_minus_hmm", "\\wait{} $-$ Hmm"),
            ("wait_std_minus_actually", "\\wait{} $-$ Actually")]
    rows = []
    for m in QWEN:
        c = load("later-cuts", m, "summary.json")["contrasts"]
        rows.append([NAMES[m]] + [delta(c.get(f"{k}/recovery"), 1) for k, _ in keys])
    out.append(table("Differences in recovery on the 200-family subset (percentage points).",
                     "tab:subset-contrasts", "@{}l" + "r" * len(keys) + "@{}", ["Model"] + [n for _, n in keys], rows,
                     size="\\scriptsize"))
    rows = []
    for m in QWEN:
        p = load("later-cuts", m, "summary.json")["probes"]["end"]
        rows.append([NAMES[m], f"{p['own_L']['auroc_at_gate']:.4f}", f"{p['own_C']['auroc_at_gate']:.4f}",
                     f"{p['transfer_std_to_own_L']['auroc_at_gate']:.4f}", f"{p['transfer_std_to_own_C']['auroc_at_gate']:.4f}",
                     f"{p['own_L']['fixed_vs_failed_auroc']:.2f}"])
    out.append(table("Last-token probes at two-thirds depth for drafts with later cuts (AUROC).", "tab:subset-probe",
                     "@{}lrrrrr@{}", ["Model", "L", "C", "Standard $\\to$ L", "Standard $\\to$ C", "Corrected vs.\\ kept (L)"], rows))
    return out


# --- Section 4: detection ---------------------------------------------------------------------------------------------

def likelihood_tables():
    rows = []
    for m in WITH_PIXTRAL:
        s = load("likelihood", m, "summary.json")
        lab, unl = s["detector"]["labeled"]["nll"], s["detector"]["unlabeled"]["nll"]
        probe = s["probe"]
        g = probe["gate_state"]
        rows.append([NAMES[m], str(s["families"]), auc(lab), auc(unl), f"{lab['fixed_vs_failed_auroc']:.2f}",
                     f"{100 * lab['oof_flags_at_fpr_0.01']['tpr']:.1f}", f"{100 * unl['oof_flags_at_fpr_0.01']['tpr']:.1f}",
                     f"{probe['curves']['unlabeled'][g]:.3f}", f"{probe['curves']['labeled_to_unlabeled'][g]:.3f}"])
    return [table("Detection of contradicted drafts in own continue by the likelihood and by the probe.", "tab:detect",
                  "@{}lrrrrrrrr@{}", ["Model", "Families", "NLL, labeled", "NLL, unlabeled", "Corr.\\ vs.\\ kept",
                                      "TPR, labeled", "TPR, unlabeled", "Probe, unlabeled", "Labeled $\\to$ unlabeled"], rows, size="\\scriptsize")]


def probe_table():
    rows = []
    for m in WITH_PIXTRAL + ["gemma-3-4b"]:
        s = load("probe", m, "summary.json")
        states = s["layers"]["states"]
        gate = 2 * states // 3
        curve = s["curves"]["end"]["contradicted"]["own_continue"]["auroc"]
        first = next(i for i, a in enumerate(curve) if a >= 0.95)
        controls = [max(s["curves"]["end"][label]["own_continue"]["auroc"]) for label in ("draft_view", "image_view", "random")]
        controls.append(max(s["curves"]["end"]["contradicted"]["noevidence_continue"]["auroc"]))
        peak = s["peaks"]["end"]["own_continue"]
        at_gate = s["behaviour"]["end"]["own_continue"]["per_layer"][gate]
        rows.append([NAMES[m], str(s["layers"]["decoder_layers"]), f"{peak['auroc']:.4f} (L{peak['layer']})",
                     f"{curve[gate]:.4f}", f"{100 * first / (states - 1):.0f}\\%", f"{max(controls):.2f}",
                     pct(at_gate["detected_failed"]), pct(at_gate["detected_fixed"]), f"{at_gate['auroc_failed_vs_fixed']:.2f}"])
    return [table("Last-token linear probe of the contradiction in own continue.",
                  "tab:probe", "@{}lrrrrrrrr@{}",
                  ["Model", "Layers", "Best layer", "Gate layer", "Depth, $\\geq$0.95", "Controls", "Kept, flagged", "Corr., flagged", "Kept vs.\\ corr."],
                  rows, size="\\scriptsize")]


# --- Section 5: test-time strategies ----------------------------------------------------------------------------------

def strategy_tables():
    out = []
    for drafts, word in (("contradicted", "Recovery"), ("supported", "Retention")):
        rows = []
        for m in WITH_PIXTRAL:
            c = load("strategies", m, "summary.json")["contrasts"]
            row = [NAMES[m]]
            for key, _ in STRATEGIES:
                entry = c.get(f"{drafts}/observation/level:{key}")
                row.append(f"{pct(entry['estimate'])} {ci(entry['ci95'])}" if entry else NA)
            rows.append(row)
        out.append(table(f"{word} (\\%) of {drafts} drafts under each test-time strategy.",
                         f"tab:strategies-{drafts}", "@{}l" + "r" * len(STRATEGIES) + "@{}",
                         ["Model"] + [n for _, n in STRATEGIES], rows, size="\\scriptsize"))
    rows = []
    for m in WITH_PIXTRAL:
        c = load("strategies", m, "summary.json")["contrasts"]
        rows.append([NAMES[m]] + [delta(c.get(f"contradicted/observation/{k}")) for k in
                                  ("majority_minus_greedy", "wait_minus_greedy")] +
                    [delta(c.get(f"supported/observation/{k}")) for k in ("wait_minus_greedy",)])
    out.append(table("Paired differences from own continue (percentage points).", "tab:strategy-contrasts",
                     "@{}lrrr@{}", ["Model", "Recovery, majority of 8", "Recovery, \\wait{}", "Retention, \\wait{}"], rows))
    rows = []
    for m in WITH_PIXTRAL:
        t = load("strategies", m, "summary.json")["token_costs"]
        row = [NAMES[m]]
        for key, _ in TOKEN_KEYS:
            entry = t.get(f"{key}/observation/contradicted")
            row.append(f"{entry['mean_generated_tokens']:.0f}" if entry else NA)
        rows.append(row)
    out.append(table("Mean number of generated tokens per contradicted draft.", "tab:tokens",
                     "@{}l" + "r" * len(TOKEN_KEYS) + "@{}", ["Model"] + [n for _, n in TOKEN_KEYS], rows))
    return out


# --- Section 6: gating ------------------------------------------------------------------------------------------------

def gate_tables():
    probe, likelihood = load("analysis", "gate_probe.json"), load("analysis", "gate_likelihood.json")
    rates = load("analysis", "gate_error_rates.json")
    rows = []
    for m in WITH_PIXTRAL:
        r = probe[m]
        rows.append([NAMES[m], pct(r["flagged"]), pct(r["accuracy_plain"]), pct(r["accuracy_always"]), pct(r["accuracy_gated"]),
                     delta(r["accuracy_gated_minus_always"]), pct(r["retention_always"]), pct(r["retention_gated"]),
                     delta(r["retention_gated_minus_always"]),
                     f"{r['mean_tokens']['plain']:.0f}/{r['mean_tokens']['wait']:.0f}/{r['mean_tokens']['gated']:.0f}"])
    out = [table("Probe-gated recheck with half of the drafts contradicted.", "tab:gate", "@{}lrrrrrrrrr@{}",
                 ["Model", "Flagged", "Acc., plain", "Acc., always", "Acc., gated", "$\\Delta$ accuracy", "Ret., always",
                  "Ret., gated", "$\\Delta$ retention", "Tokens"], rows, size="\\scriptsize")]
    rows = []
    for m in WITH_PIXTRAL:
        for p in ("0.05", "0.1"):
            r = rates[m][p]
            a = r["accuracy"]
            rows.append([NAMES[m] if p == "0.05" else "", f"{100 * float(p):.0f}\\%", f"{a['plain']:.1f}", f"{a['always']:.1f}",
                         f"{a['gated']:.1f}", delta(r["gated_minus_always"], 1), f"{r['flagged']:.1f}", f"{r['precision']:.1f}",
                         f"{r['extra_tokens_over_plain']['always']:.1f}", f"{r['extra_tokens_over_plain']['gated']:.1f}"])
    out.append(table("Probe-gated recheck with 5\\% or 10\\% of the drafts contradicted.", "tab:prevalence", "@{}llrrrrrrrr@{}",
                     ["Model", "$\\pi$", "Plain", "Always", "Gated", "Gated $-$ always", "Flagged", "Precision",
                      "Extra tokens, always", "Extra tokens, gated"], rows, size="\\scriptsize"))
    rows = []
    for m in WITH_PIXTRAL:
        r = likelihood[m]["supported_flagged_0.01"]
        rows.append([NAMES[m], f"{r['tpr']:.1f}", f"{r['fpr']:.2f}", f"{r['0.5']['accuracy']['nll_gated']:.1f}",
                     f"{r['0.05']['accuracy']['nll_gated']:.1f}", f"{rates[m]['0.05']['accuracy']['gated']:.1f}",
                     f"{r['0.05']['precision']:.1f}", f"{r['0.05']['extra_tokens']['nll_gated']:.1f}"])
    out.append(table("Likelihood-gated recheck.", "tab:nll-gate", "@{}lrrrrrrr@{}",
                     ["Model", "TPR", "FPR", "Acc., 50\\%", "Acc., 5\\%", "Probe gate, 5\\%", "Precision, 5\\%", "Extra tokens, 5\\%"],
                     rows))
    return out


# --- Section 7: steering, ablation and mediation ---------------------------------------------------------------------

def steering_tables():
    groups = [steering_group(*group) for group in STEERING_GROUPS]
    return [g[0] for g in groups] + [part for g in groups for part in g[1:]] + mediation_table()    # the settings come first


def steering_group(models: list[str], suffix: str, who: str) -> list[str]:
    summaries = {m: load("steering", m, "summary.json") for m in models}
    features = {m: summaries[m]["features"] for m in models}
    header = ["Intervention"] + [NAMES[m] for m in models]
    spec = "@{}l" + "r" * len(models) + "@{}"
    out = []

    rows = []
    for vector in ("A", "B", "C"):
        row = [f"$v_{vector}$"]
        for m in models:
            sel = summaries[m]["selection"].get(vector)
            row.append(f"state {sel['state']}, {MODES[sel['mode']]}, $\\alpha={sel['alpha']}$" if sel else NA)
        rows.append(row)
    out.append(table(f"Selected steering settings: {who}.",
                     "tab:selection" + suffix, spec, ["Direction"] + header[1:], rows, size="\\scriptsize"))

    rows = []
    for key, name in STEERED:
        row = [name]
        for m in models:
            s = summaries[m]
            metric = s["test"]["metrics"].get(key)
            if metric is None:
                row.append(NA)
                continue
            text = f"{pct(metric['recovery'])}/{pct(metric['retention'])}"
            if key != "none":
                text += f"; {delta(s['test']['minus_none'][key]['recovery'])}"
            row.append(text)
        rows.append(row)
    ref = ["\\wait{} inserted as text"]
    for m in models:
        s = summaries[m]
        ref.append(f"{pct(s['test']['references']['wait_inline']['recovery'])}/"
                   f"{pct(s['test']['references']['wait_inline']['retention'])}; "
                   f"{delta(s['test']['references_minus_plain']['wait_inline']['recovery'])}")
    rows.insert(1, ref)
    out.append(table("Steering in own continue on 200 held-out families: recovery\\,/\\,retention (\\%) and change in recovery "
                     f"(percentage points); {who}.", "tab:steer" + suffix, spec, header, rows, size="\\scriptsize"))

    rows = []
    for condition, label in (("own_continue", "Own"), ("user_neutral", "User")):
        for key, name in [("none", "no ablation")] + ABLATIONS:
            row = [f"{label}: {name}"]
            for m in models:
                block = summaries[m]["ablation"][condition]
                metric = block["metrics"].get(key)
                if metric is None:
                    row.append(NA)
                    continue
                text = f"{pct(metric['recovery'])}/{pct(metric['retention'])}"
                if key != "none":
                    text += f"; {delta(block['minus_none'][key]['recovery'])}"
                row.append(text)
            rows.append(row)
    out.append(table("Mean-ablation of the contradiction direction: recovery\\,/\\,retention (\\%) and change in recovery "
                     f"(percentage points); {who}.", "tab:ablation" + suffix, spec, header, rows, size="\\scriptsize"))

    rows = []
    for name, getter in (
            ("$\\cos(v_A, v_C)$ at the candidate states",
             lambda f: ", ".join(f"{g['cos_A_C']:.2f}" for g in f["geometry"] if g["state"] in f["candidate_states"])),
            ("Classifier, corrected vs.\\ kept (highest AUROC)",
             lambda f: f"{f['fixed_vs_failed']['peak_end_auroc']:.2f} {{\\scriptsize[{f['fixed_vs_failed']['peak_end_ci95'][0]:.2f}, "
                       f"{f['fixed_vs_failed']['peak_end_ci95'][1]:.2f}]}}"),
            ("Contradiction probe at the candidate states (AUROC)",
             lambda f: ", ".join(f"{f['gate'][str(st)]['test_auroc']:.3f}" for st in f["candidate_states"]))):
        rows.append([name] + [getter(features[m]) for m in models])
    erasure = ["Probe refitted after ablation, own / user (AUROC)"]
    for m in models:
        e = summaries[m]["checks"]["erasure"]
        medians = []
        for condition in ("own_continue", "user_neutral"):
            curve = e[condition]["end"]
            upper = sorted(curve[len(curve) // 2:])
            medians.append(f"{upper[len(upper) // 2]:.3f}")
        erasure.append(" / ".join(medians))
    rows.append(erasure)
    out.append(table(f"Analyses of the hidden states before generation; {who}.", "tab:features" + suffix, spec,
                     ["Measure"] + header[1:], rows, size="\\scriptsize"))

    return out


def mediation_table():
    keys = [("none", "No intervention"), ("wait", "\\wait{}"), ("ablate_A_value", "$v_{A,\\mathrm{val}}$ ablated"),
            ("wait_ablate_A_value", "$v_{A,\\mathrm{val}}$ ablated, \\wait{}"), ("C", "$+v_C$"),
            ("C_ablate_A_value", "$v_{A,\\mathrm{val}}$ ablated, $+v_C$"), ("ablate_random", "Random plane ablated"),
            ("wait_ablate_random", "Random plane ablated, \\wait{}")]
    rows = []
    for key, name in keys:
        row = [name]
        for m in MEDIATION_MODELS:
            s = load("mediation", m, "summary.json")
            metric = s["metrics"][key]
            text = f"{pct(metric['recovery'])}/{pct(metric['retention'])}"
            if key.startswith("wait_ablate"):
                text += f"; {delta(s['wait_ablated_minus_wait'][key]['recovery'])}"
            row.append(text)
        rows.append(row)
    return [table("Recheck after mean-ablation of the contradiction direction: recovery\\,/\\,retention (\\%).",
                     "tab:mediate", "@{}l" + "r" * len(MEDIATION_MODELS) + "@{}",
                     ["Intervention"] + [NAMES[m] for m in MEDIATION_MODELS], rows, size="\\scriptsize")]


# --- Section 9: the models' own misreadings -----------------------------------------------------------------------------------

def natural_tables():
    rows = []
    for m in NATURAL:
        s = load("natural", m, "summary.json")
        cells, c = s["cells"], s["contrasts"]
        rows.append([NAMES[m], str(cells["own_continue/contradicted"]["n"]), str(cells["own_continue/contradicted"]["families"]),
                     f"{cells['own_continue/contradicted']['rate']:.1f}", f"{cells['user_neutral/contradicted']['rate']:.1f}",
                     f"{cells['wait_inline/contradicted']['rate']:.1f}", f"{cells['own_continue/supported']['rate']:.1f}",
                     f"{cells['wait_inline/supported']['rate']:.1f}", delta(c["wait_minus_own/contradicted"], 1)])
    out = [table("Recovery and retention (\\%) on the models' own misreadings of unlabeled charts.",
                 "tab:natural", "@{}lrrrrrrrr@{}",
                 ["Model", "Drafts", "Families", "Rec., own", "Rec., user", "Rec., \\wait{}", "Ret., own", "Ret., \\wait{}",
                  "\\wait{} $-$ own"],
                 rows, size="\\scriptsize")]
    by_chart = load("analysis", "natural_by_chart.json")
    rows = []
    for m in NATURAL:
        s = load("natural-detection", m, "summary.json")
        charts = s["by_chart"]
        row = [NAMES[m], " / ".join(f"{charts[c]['contradicted']}/{charts[c]['supported']}" for c in ("bar", "line", "pie")),
               auc(s["detector"]["nll_read"]), auc(s["probe"]["gate_state"])]
        for chart in ("bar", "line"):
            e = by_chart[m][chart]
            row += [auc(e.get("nll_read")), auc(e.get("probe_gate"))]
        rows.append(row)
    out.append(table("Detection of the models' own misreadings of unlabeled charts (AUROC).",
                     "tab:natdetect", "@{}llrrrrrr@{}",
                     ["Model", "Drafts", "NLL, pooled", "Probe, pooled", "NLL, bar", "Probe, bar", "NLL, line", "Probe, line"],
                     rows, size="\\scriptsize"))
    return out


# --- Prompts and models -----------------------------------------------------------------------------------------------

def prompts():
    drafts = read_json(ROOT / "configs/drafts.json")
    placement, strategies = read_json(ROOT / "configs/placement.json")["texts"], read_json(ROOT / "configs/strategies.json")["texts"]
    blocks = [("Question prompt, appended to each chart question", drafts["trace_instruction"]),
              ("User turn (also used for forced)",
               drafts["user_continuation_template"]),
              ("Other continue, note in the user turn", placement["other_continue_note"]),
              ("Restart, second user turn", placement["own_restart_turn"]),
              ("Other restart", placement["other_restart_template"]),
              ("Check, inserted after the draft", placement["generic_observation"]),
              ("Think, inserted after the draft", strategies["think"]),
              ("Recheck cue, inserted after the draft", strategies["wait"])]
    return ["\\medskip\\noindent\\begin{minipage}{\\linewidth}\n\\textbf{%s}\n\\begin{Verbatim}[breaklines=true,"
            "fontsize=\\footnotesize,frame=single]\n%s\n\\end{Verbatim}\n\\end{minipage}\n" % b
            for b in blocks]


def models():
    code = lambda text: "\\texttt{" + text.replace("_", "\\_") + "}"
    rows = [[m["name"], code(m["model_id"]), code(m["revision"][:12])]
            for m in read_json(ROOT / "configs/models.json")["models"]]
    return [table("Model checkpoints.",
                  "tab:models", "@{}lll@{}", ["Model", "Checkpoint", "Revision"], rows)]


def main():
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/tables")
    args = parser.parse_args()
    RESULTS = args.results
    args.out.mkdir(parents=True, exist_ok=True)
    parts = {"models": models, "prompts": prompts, "placement": placement_tables, "subset": subset_tables, "likelihood": likelihood_tables,
             "probe": probe_table, "strategies": strategy_tables, "gate": gate_tables, "steering": steering_tables, "natural": natural_tables}
    for name, build in parts.items():
        (args.out / f"{name}.tex").write_text("% Generated by analysis/tables.py; do not edit.\n" + "\n".join(build()), encoding="utf-8")
    print(f"Wrote {len(parts)} files to {args.out}")


if __name__ == "__main__":
    main()
