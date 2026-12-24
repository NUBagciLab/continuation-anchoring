# Results

Summaries of the paper's runs: counts, rates, 95% family-bootstrap intervals and AUROCs. Each stage in
[anchoring/stages/](../anchoring/stages) writes `<stage>/<model>/summary.json`, and the scripts in [analysis/](../analysis) write
`analysis/*.json` from the outputs for each draft. Those outputs and the hidden states are not included; the stages write them locally.

| Files | Content | Paper |
|---|---|---|
| `placement/` | recovery and retention for each draft position | Table 1, §3 |
| `analysis/placement_contrasts.json` | restart and stated-author contrasts | §3 |
| `later-cuts/` | 200-family subset: forced position, later cuts, other cues | Table 2, §3–§5 |
| `likelihood/` | likelihood of the edited values, labeled and unlabeled charts | §4 |
| `probe/`, `analysis/probe_scores.json` | probe AUROC by layer with controls; scores by outcome | Figure 2, §4 |
| `strategies/` | test-time strategies on all qualifying families | Table 3, §5 |
| `strategies-200/` | the same on 200 families | `Wait,` in Table 2 |
| `analysis/gate_probe.json` | the probe gate with half of the drafts contradicted | Table 4, §6 |
| `analysis/gate_error_rates.json` | the probe gate at 5%, 10% and 50% errors | Table 4, §6 |
| `analysis/gate_likelihood.json` | the likelihood gate | Table 4, §6 |
| `steering/` | directions, their selection, steering and ablation on held-out families | Table 5, §7 |
| `mediation/` | `Wait,` and v_C with the contradiction direction removed | Table 5, §7 |
| `analysis/wait_restatement.json` | the values that a recheck writes | §7 |
| `natural/`, `natural-detection/`, `analysis/natural_by_chart.json` | the models' own misreadings and their detection | §9 |

Not every study covers every model. The outputs of Gemma 3 for each draft were not kept, so the files in `analysis/` leave it out where
they need them.

Names used in the files: `observation` is a misread value and `calculation` a wrong result line (the paper uses the first);
`user_neutral` is the user turn, `noevidence_continue` is no image, `cue_generic` is the check sentence and `wait_inline` is `Wait,`;
`fixed` and `failed` drafts are those that the model corrects and keeps. [configs/](../configs) defines every condition.
