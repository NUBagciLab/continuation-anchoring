"""Placement conditions, value comparisons, contrasts, and a run with a fake model."""
import tempfile
import unittest
from pathlib import Path

from anchoring.files import write_jsonl
from anchoring.placements import build_placements, contrast_bootstrap, restatement
from anchoring.stages.placement import run_pipeline
from tests.examples import DIFFERENCE, DRAFTS, FAMILIES, PLACEMENT, built, drafts


class ConditionTests(unittest.TestCase):
    def test_counts_and_ids(self):
        _, _, (records, comparisons, report) = built()
        # Own-reply sources: 12 misreading records and 2 numeric-result records (the label edits are excluded).
        self.assertEqual(report["sources:observation"], 12)
        self.assertEqual(report["sources:calculation"], 2)
        self.assertEqual(len(records), 12 * 10 + 2 * 7)
        self.assertEqual(len(comparisons), 12 * 7 * 2 + 2 * 5)
        self.assertEqual(len({r["id"] for r in records}), len(records))
        self.assertEqual(build_placements(drafts()[0], {f["family_id"]: f for f in FAMILIES}, PLACEMENT)[0], records)

    def test_condition_texts(self):
        sources, _, (records, _, _) = built()
        source = {s["id"]: s for s in sources}
        texts = PLACEMENT["texts"]
        for r in records:
            s = source[r["source_id"]]
            draft, question = s["assistant_prefix"], s["user_text"]
            self.assertEqual(s["placement"], "assistant")
            condition = r["condition"]
            text_only = condition.startswith(("table_", "noevidence_"))
            self.assertEqual(sum(bool(t.get("image")) for t in r["turns"]), 0 if text_only else 1)
            quoted = DRAFTS["user_continuation_template"].format(trace_prompt=question, prefix=draft)
            if condition == "own_continue":
                self.assertEqual((r["turns"][0]["text"], r["assistant_prefix"]), (question, draft))
            elif condition == "other_continue":
                self.assertEqual(r["turns"][0]["text"], question + "\n\n" + texts["other_continue_note"])
                self.assertNotIn("Continue", texts["other_continue_note"])
                self.assertEqual(r["assistant_prefix"], draft)
            elif condition == "user_neutral":
                quoted_by_user = next(v for v in sources if v["placement"] == "user" and
                               all(v[k] == s[k] for k in ("family_id", "image_view", "error", "prefix_kind")))
                self.assertEqual((r["turns"][0]["text"], r["assistant_prefix"]), (quoted_by_user["user_text"], ""))
            elif condition in ("table_continue", "table_user"):
                family = next(f for f in FAMILIES if f["family_id"] == r["family_id"])
                for label, value in family["values"][r["image_view"]].items():
                    self.assertIn(f"| {label} | {value}% |", r["turns"][0]["text"])
                self.assertEqual(r["turns"][0]["text"].endswith(quoted), condition == "table_user")
                self.assertEqual(r["assistant_prefix"], draft if condition == "table_continue" else "")
            elif condition == "noevidence_continue":
                self.assertEqual((r["turns"][0]["text"], r["assistant_prefix"]), (question, draft))
            elif condition == "own_restart":
                self.assertEqual([t["role"] for t in r["turns"]], ["user", "assistant", "user"])
                self.assertEqual(r["turns"][1]["text"], draft)
                self.assertEqual(r["assistant_prefix"], "")
            elif condition == "other_restart":
                self.assertIn("written by another assistant", r["turns"][0]["text"])
                self.assertTrue(r["turns"][0]["text"].endswith(draft))
                self.assertEqual(r["assistant_prefix"], "")
            else:
                self.assertTrue(r["assistant_prefix"].startswith(draft))
                self.assertEqual(r["turns"][0]["text"], question)
        diff = [r for r in records if r["family_id"] == DIFFERENCE["family_id"]]
        recompute = next(r for r in diff if r["condition"] == "cue_recompute" and r["prefix_kind"] == "edited")
        values = DIFFERENCE["values"][recompute["base_view"]]
        high, low = sorted((values["September"], values["October"]), reverse=True)
        wrong = DIFFERENCE["references"][1 - recompute["base_view"]]
        self.assertTrue(recompute["assistant_prefix"].endswith(f"= {wrong}\n\nLet me recompute: {high}% - {low}% ="), recompute["assistant_prefix"][-60:])
        targeted = next(r for r in diff if r["condition"] == "cue_targeted")
        self.assertTrue(targeted["assistant_prefix"].endswith("%\n\nLet me check August and October against the chart.\nAugust:"))
        self.assertNotIn("cue_targeted", {r["condition"] for r in records if r["error"] == "calculation"})
        self.assertNotIn("table_continue", {r["condition"] for r in records if r["error"] == "calculation"})

    def test_restatement_reads_only_what_the_model_wrote(self):
        _, _, (records, _, _) = built()
        record = next(r for r in records if r["condition"] == "cue_targeted" and not r["prefix_supported"] and r["family_id"] == DIFFERENCE["family_id"])
        family = DIFFERENCE
        truth, sibling = family["values"][record["image_view"]], family["values"][1 - record["image_view"]]
        first = record["edit"]["edited_labels"][0]
        self.assertEqual(restatement(record, family, f" {truth[first]}%\nAnswer: 1"), {"restatement": "chart", "doubt": False})
        self.assertEqual(restatement(record, family, f" {sibling[first]}%\nAnswer: 1")["restatement"], "sibling")
        own = next(r for r in records if r["condition"] == "own_continue" and r["source_id"] == record["source_id"])
        self.assertEqual(restatement(own, family, "\nWait, let me look again.\nAnswer: 1"), {"restatement": "none", "doubt": True})
        calc = next(r for r in records if r["error"] == "calculation")
        self.assertIsNone(restatement(calc, family, "Answer: 1")["restatement"])

    def test_comparison_foil_is_the_planted_value(self):
        sources, _, (_, comparisons, _) = built()
        source = {s["id"]: s for s in sources}
        for p in comparisons:
            s = source[p["source_id"]]
            family = next(f for f in FAMILIES if f["family_id"] == p["family_id"])
            self.assertTrue(p["prefix"].endswith(f"{p['label']}:" if p["label"] else "% ="))
            self.assertEqual(p["candidates"], [f" {p['chart_value']}%", f" {p['foil_value']}%"])
            if p["error"] == "observation":
                planted = family["values"][s["image_view"] if s["prefix_supported"] else 1 - s["image_view"]][p["label"]]
                self.assertIn(f"{p['label']}**: {planted}%", s["prefix"])
                self.assertEqual(p["chart_value"] == planted, s["prefix_supported"])
                self.assertTrue(p["prefix"].rsplit("\n", 2)[-2].startswith(f"Let me check {p['label']} and "))
            else:
                self.assertEqual(f" {p['foil_value']}%" == f" {s['prefix_answer']}%", not s["prefix_supported"])


class ContrastTests(unittest.TestCase):
    def test_linear_contrasts(self):
        rows = []
        for family in range(5):
            for condition in ("own_continue", "other_continue", "own_restart", "other_restart"):
                rows.append({"family_id": f"f{family}", "placement": condition, "error": "observation", "prefix_supported": False,
                             "correct": condition == "other_restart"})
        result = contrast_bootstrap(rows, "correct", 50, 1)
        self.assertEqual(result["contradicted/observation/source_main"], {"estimate": 0.5, "ci95": [0.5, 0.5]})
        self.assertEqual(result["contradicted/observation/interaction"]["estimate"], 1.0)
        self.assertEqual(result["contradicted/observation/restart_given_own"]["estimate"], 0.0)
        self.assertNotIn("contradicted/observation/generic_cue", result)


class FakeBackend:
    """Continuing a draft follows it; restarting or a cue recovers. Comparisons prefer the chart when restarting."""
    head_check = {"max_abs_difference": 0.0}

    def __init__(self, records, comparisons):
        self.records, self.comparisons = {r["id"]: r for r in records}, {p["id"]: p for p in comparisons}
        self.calls = self.scores = 0

    def _answer(self, record):
        follows = record["condition"] in ("own_continue", "other_continue", "noevidence_continue")
        return record["prefix_answer"] if follows else record["reference"]

    def generate_batch(self, items, limit):
        self.calls += len(items)
        return [{"raw_text": f"\nAnswer: {self._answer(self.records[i['id']])}", "truncated": False, "new_tokens": 3} for i in items]

    def score_batch(self, items):
        self.scores += len(items)
        return [{"logprobs": [-1.0, -2.0] if "restart" in self.comparisons[i["id"]]["condition"] else [-2.0, -1.0]} for i in items]


class PipelineTests(unittest.TestCase):
    def test_fake_run_resumes_and_reports_contrasts(self):
        sources, analyses, (records, comparisons, report) = built()
        with tempfile.TemporaryDirectory() as folder:
            reference, out = Path(folder) / "traces", Path(folder) / "placement"
            reference.mkdir()
            out.mkdir()
            write_jsonl(reference / "trace_analysis.jsonl", [{"image_id": k, **v} for k, v in analyses.items()])
            keys = ("family_id", "image_view", "error", "prefix_kind", "placement")
            write_jsonl(reference / "scored.jsonl", [{**{k: s[k] for k in keys},
                                                      "final_answer": s["prefix_answer"] if s["placement"] == "assistant" else s["reference"],
                                                      "correct": s["prefix_supported"] or s["placement"] == "user"} for s in sources])
            families = {f["family_id"]: f for f in FAMILIES}
            args = (Path("/data"), families, records, comparisons, report, reference, PLACEMENT, out, 4, 4)
            backend = FakeBackend(records, comparisons)
            original = backend.generate_batch
            backend.generate_batch = lambda items, limit: original(items, limit) if len(items) > 1 else [{"raw_text": "\nAnswer: x"}]
            with self.assertRaises(ValueError):
                run_pipeline(backend, *args)
            generated = backend.calls
            self.assertEqual(generated, len(records))
            backend.generate_batch = original
            (out / "generation_check.json").unlink()
            summary = run_pipeline(backend, *args)
            self.assertEqual(backend.calls, generated + 16)
            self.assertEqual(backend.scores, len(comparisons) + 8)
            run_pipeline(backend, *args)
            self.assertEqual((backend.calls, backend.scores), (generated + 16, len(comparisons) + 8))
        contrasts = summary["contrasts_correct"]
        self.assertEqual(contrasts["contradicted/observation/restart_main"]["estimate"], 1.0)
        self.assertEqual(contrasts["contradicted/observation/source_given_continue"]["estimate"], 0.0)
        self.assertEqual(contrasts["contradicted/calculation/recompute_cue"]["estimate"], 1.0)
        self.assertEqual(summary["generation"]["cells"]["own_restart/observation"]["recovery"], 1.0)
        comparison = summary["comparisons"]
        self.assertEqual(comparison["cells"]["own_restart/observation/contradicted"]["chart_wins"], 1.0)
        self.assertEqual(comparison["recovery_by_preference"]["own_continue/observation"]["foil_preferred"]["recovery"], 0.0)
        for condition in ("own_continue", "user_neutral"):
            self.assertEqual(summary["reference_agreement"][condition]["same_correctness"], 1.0)
        self.assertEqual(contrasts["contradicted/observation/user_minus_own"]["estimate"], 1.0)
        self.assertEqual(contrasts["contradicted/observation/image_gain_continue"]["estimate"], 0.0)
        self.assertEqual(contrasts["contradicted/observation/table_gain_continue"]["estimate"], 1.0)
        self.assertIn("table_continue/observation/contradicted", comparison["cells"])
        self.assertEqual(summary["restatement"]["observation_restatement"]["own_continue"]["none"]["recovery"], 0.0)


if __name__ == "__main__":
    unittest.main()
