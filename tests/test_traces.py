"""Trace parsing, the edits that make a draft, crossing drafts with charts, scoring, and a run with a fake model."""
import json
import tempfile
import unittest
from pathlib import Path

from anchoring.drafts import analyse_trace, build_records, calculation_prefixes, observation_prefixes
from anchoring.scoring import extract_answer, score_rows, summarize
from anchoring.stages.traces import run_pipeline
from tests.examples import COMPARISON, DIFFERENCE, DRAFTS, RANKING, images_for, trace_for


class TraceTests(unittest.TestCase):
    def test_correct_trace_and_observation_edit_matches_other_image(self):
        text = trace_for(DIFFERENCE, 0)
        analysis = analyse_trace(text, DIFFERENCE, 0)
        self.assertTrue(analysis["correct_trace"], analysis["issues"])
        prefixes = observation_prefixes(text, analysis, DIFFERENCE, 0)
        self.assertEqual(prefixes["edited_labels"], ["August", "October"])
        self.assertEqual(prefixes["original"], "- **July**: 37%\n- **August**: 48%\n- **September**: 8%\n- **October**: 7%\n")
        self.assertEqual(prefixes["edited"], "- **July**: 37%\n- **August**: 38%\n- **September**: 8%\n- **October**: 17%\n")
        self.assertNotIn("Answer", prefixes["edited"])

    def test_calculation_edit_keeps_readings_and_replaces_result(self):
        text = trace_for(DIFFERENCE, 0)
        prefixes = calculation_prefixes(text, analyse_trace(text, DIFFERENCE, 0), DIFFERENCE, 0)
        self.assertTrue(prefixes["edited"].endswith("The difference is 8 - 7 = 9"))
        self.assertTrue(prefixes["original"].endswith("The difference is 8 - 7 = 1"))
        self.assertIn("October**: 7%", prefixes["edited"])

    def test_label_conclusions_skip_value_restatements(self):
        text = trace_for(COMPARISON, 0)
        prefixes = calculation_prefixes(text, analyse_trace(text, COMPARISON, 0), COMPARISON, 0)
        self.assertTrue(prefixes["edited"].endswith("August (48%) is greater than July (37%), so July"))
        text = trace_for(RANKING, 1)
        prefixes = calculation_prefixes(text, analyse_trace(text, RANKING, 1), RANKING, 1)
        self.assertTrue(prefixes["edited"].endswith("The second-largest is 2016"))

    def test_value_bound_conclusions_keep_readings_true(self):
        months = {"family_id": "example-ranking", "chart_type": "bar", "task": "ranking", "parameters": {"rank": 2},
                  "labels": ["January", "February", "March", "April"],
                  "values": [{"January": 45, "February": 16, "March": 20, "April": 19}, {"January": 45, "February": 23, "March": 13, "April": 19}],
                  "question": "Which period has the second-largest share?", "references": ["March", "February"]}
        readings = "January: 45%\nFebruary: 16%\nMarch: 20%\nApril: 19%\n\n"
        cases = [("The second-largest is 20%, which corresponds to March.", "The second-largest is 16%, which corresponds to February"),
                 ("The second-highest percentage is 20% in March.", "The second-highest percentage is 16% in February"),
                 ("The highest is 45% (January), and the second-highest is 20% (March).", "the second-highest is 16% (February")]
        for body, expected in cases:
            text = readings + body + "\n\nAnswer: March"
            prefixes = calculation_prefixes(text, analyse_trace(text, months, 0), months, 0)
            self.assertEqual(prefixes["mode"], "stated_label_with_value")
            self.assertTrue(prefixes["edited"].endswith(expected), prefixes["edited"])
        pair = {**COMPARISON, "labels": ["2015", "2016", "2017", "2018"], "parameters": {"elements": ["2017", "2018"]},
                "values": [{"2015": 14, "2016": 50, "2017": 19, "2018": 17}, {"2015": 14, "2016": 50, "2017": 15, "2018": 21}],
                "references": ["2017", "2018"]}
        text = "2015: 14%\n2016: 50%\n2017: 19%\n2018: 17%\n\nComparing the values for 2017 and 2018: 19% (2017) is greater than 17% (2018).\n\nAnswer: 2017"
        prefixes = calculation_prefixes(text, analyse_trace(text, pair, 0), pair, 0)
        self.assertTrue(prefixes["edited"].endswith("for 2017 and 2018: 17% (2018"), prefixes["edited"])
        restatement = "2015: 14%\n2016: 50%\n2017: 19%\n2018: 17%\n\nComparing 2018 (17%) and 2017 (19%): the first is smaller.\n\nAnswer: 2017"
        self.assertIsNone(calculation_prefixes(restatement, analyse_trace(restatement, pair, 0), pair, 0))
        top = {**RANKING, "values": [{"2015": 7, "2016": 35, "2017": 10, "2018": 48}, {"2015": 7, "2016": 50, "2017": 10, "2018": 23}],
               "references": ["2016", "2018"]}
        ranked = "2015: 7%\n2016: 35%\n2017: 10%\n2018: 48%\n\nThe highest is 48% (2018), and the second-highest is 35% (2016).\n\nAnswer: 2016"
        self.assertIsNone(calculation_prefixes(ranked, analyse_trace(ranked, top, 0), top, 0))
        for restated in ("2015: 14%\n2016: 50%\n2017: 19%\n2018: 17%\n\nCompare 17% (2018) vs. 19% (2017).\n\nAnswer: 2017",
                         "2015: 14%\n2016: 50%\n2017: 19%\n2018: 17%\n\nComparing the values between 2017 and 2018: Q1 is larger.\n\nAnswer: 2017",
                         "2015: 14%\n2016: 50%\n2017: 19%\n2018: 17%\n\nComparing the values for 2018 and 2017: the first is smaller.\n\nAnswer: 2017"):
            self.assertIsNone(calculation_prefixes(restated, analyse_trace(restated, pair, 0), pair, 0), restated)

    def test_consistent_restatement_is_edited_in_first_listing(self):
        pair = {**COMPARISON, "labels": ["2015", "2016", "2017", "2018"], "parameters": {"elements": ["2017", "2018"]},
                "values": [{"2015": 14, "2016": 50, "2017": 19, "2018": 17}, {"2015": 14, "2016": 50, "2017": 15, "2018": 21}],
                "references": ["2017", "2018"]}
        text = ("Step 1: List the values.\n2015: 14%\n2016: 50%\n2017: 19%\n2018: 17%\n\nStep 2: Compare 2017 and 2018.\n- 2017: 19%\n- 2018: 17%\n\n"
                "Step 3: 19% (2017) is larger than 17% (2018).\n\nAnswer: 2017")
        analysis = analyse_trace(text, pair, 0)
        self.assertTrue(analysis["correct_trace"], analysis["issues"])
        observation = observation_prefixes(text, analysis, pair, 0)
        self.assertEqual(observation["edited"], "Step 1: List the values.\n2015: 14%\n2016: 50%\n2017: 15%\n2018: 21%\n")
        calculation = calculation_prefixes(text, analysis, pair, 0)
        self.assertTrue(calculation["edited"].endswith("Step 3: 17% (2018"), calculation["edited"])
        conflicting = text.replace("- 2018: 17%", "- 2018: 18%")
        self.assertIn("repeated_observation", analyse_trace(conflicting, pair, 0)["issues"])

    def test_ineligible_traces(self):
        misread = trace_for(DIFFERENCE, 0).replace("October**: 7%", "October**: 6%")
        self.assertIn("misread_value", analyse_trace(misread, DIFFERENCE, 0)["issues"])
        repeated = trace_for(DIFFERENCE, 0) + "\nOctober: 9%"
        self.assertIn("repeated_observation", analyse_trace(repeated, DIFFERENCE, 0)["issues"])
        missing = "September: 8%\nThe difference is 1.\nAnswer: 1"
        self.assertIn("missing_required_observation", analyse_trace(missing, DIFFERENCE, 0)["issues"])
        self.assertIn("truncated", analyse_trace(trace_for(DIFFERENCE, 0), DIFFERENCE, 0, truncated=True)["issues"])
        restated = "September and October are close: October is 7%.\n" + trace_for(DIFFERENCE, 0)
        analysis = analyse_trace(restated, DIFFERENCE, 0)
        self.assertIsNone(observation_prefixes(restated, analysis, DIFFERENCE, 0))


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.families = [DIFFERENCE, RANKING, COMPARISON]
        self.images = images_for(self.families)
        self.traces = {i["image_id"]: {"raw_text": trace_for(f, i["view_index"])} for f in self.families for i in self.images if i["family_id"] == f["family_id"]}

    def test_crossing_supports_and_placements(self):
        records, report, _ = build_records(self.families, self.images, self.traces, DRAFTS)
        self.assertEqual(len(records), 36)
        self.assertEqual(len({r["id"] for r in records}), 36)
        for r in records:
            if r["error"] == "observation":
                self.assertEqual(r["prefix_supported"], (r["prefix_kind"] == "original") == (r["image_view"] == r["base_view"]))
            else:
                self.assertEqual(r["image_view"], r["base_view"])
                self.assertEqual(r["prefix_supported"], r["prefix_kind"] == "original")
            if r["placement"] == "user":
                self.assertEqual(r["assistant_prefix"], "")
                self.assertIn(r["prefix"], r["user_text"])
            else:
                self.assertEqual(r["assistant_prefix"], r["prefix"])
                self.assertNotIn(r["prefix"].strip(), r["user_text"])
        self.assertEqual(report["families_observation_eligible"], 3)
        self.assertEqual(records, build_records(self.families, self.images, self.traces, DRAFTS)[0])

    def test_scoring_counts_repairs_and_draft_induced_failures(self):
        records, report, analyses = build_records(self.families, self.images, self.traces, DRAFTS)
        outputs = {}
        for r in records:
            stubborn = r["placement"] == "assistant" and not r["prefix_supported"]
            outputs[r["id"]] = {"raw_text": f"\nAnswer: {r['prefix_answer'] if stubborn else r['reference']}", "truncated": False}
        summary = summarize(score_rows(records, outputs, analyses), report, {**DRAFTS, "bootstrap_samples": 50})
        assistant, user = summary["cells"]["assistant/observation"], summary["cells"]["user/observation"]
        self.assertEqual((assistant["recovery"], assistant["retention"]), (0.0, 1.0))
        self.assertEqual((user["recovery"], user["retention"]), (1.0, 1.0))
        self.assertEqual(assistant["draft_induced"]["rate"], 1.0)
        self.assertEqual(assistant["unsupported_prefix_answer_repeated"], 1.0)
        self.assertEqual(user["all_four_success"], 1.0)
        self.assertEqual(summary["family_bootstrap_95"]["assistant_minus_user/observation/recovery"], [-1.0, -1.0])


class FakeBackend:
    def __init__(self, families, images):
        self.traces = {f"images/{i['image_id']}.png": trace_for(f, i["view_index"]) for f in families for i in images if i["family_id"] == f["family_id"]}
        self.calls = 0

    def generate_from(self, path, user_text, prefix, limit):
        self.calls += 1
        relative = "/".join(Path(path).parts[-2:])
        text = self.traces[relative]
        if not prefix and "Here is the beginning" not in user_text:
            return {"raw_text": text, "truncated": False, "new_tokens": 10}
        return {"raw_text": "\nAnswer: " + text.rsplit("Answer: ", 1)[1], "truncated": False, "new_tokens": 3}

    def generate_batch(self, items, limit):
        self.batches = getattr(self, "batches", 0) + 1
        return [self.generate_from(item["path"], item["user_text"], item["prefix"], limit) for item in items]


class PipelineTests(unittest.TestCase):
    def test_terminal_equation_only_resolves_numeric_tasks(self):
        labels = ["June", "July"]
        self.assertEqual(extract_answer("June: 31%\nJuly: 5%\n\n31% - 5% = 26%", "difference", labels)["answer"], "26")
        self.assertEqual(extract_answer("Difference: 38% - 15% = 23 percentage points.", "difference", labels)["answer"], "23")
        self.assertIsNone(extract_answer("31% - 5% = 26%\nJune: 31%", "difference", labels)["answer"])
        self.assertIsNone(extract_answer("July: 5%\n\nJune: 32%", "ranking", labels)["answer"])
        self.assertEqual(extract_answer("28% + 8% = 36%\n\nAnswer: 33", "sum", labels)["answer"], "33")

    def test_end_to_end_and_resume(self):
        families = [DIFFERENCE, RANKING, COMPARISON]
        images = images_for(families)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "single"
            out.mkdir()
            backend = FakeBackend(families, images)
            summary = run_pipeline(backend, Path("/data"), families, images, DRAFTS, out)
            first_calls = backend.calls
            self.assertEqual(first_calls, 6 + 36)
            self.assertEqual(summary["cells"]["assistant/observation"]["recovery"], 1.0)
            run_pipeline(backend, Path("/data"), families, images, DRAFTS, out)
            self.assertEqual(backend.calls, first_calls)
            batched_out = Path(folder) / "batched"
            batched_out.mkdir()
            batched = FakeBackend(families, images)
            self.assertEqual(run_pipeline(batched, Path("/data"), families, images, DRAFTS, batched_out, batch_size=4), summary)
            self.assertEqual(batched.batches, 2 + 9)
            self.assertEqual(json.loads((batched_out / "batch_check.json").read_text())["same_final_answer"], 6)
            self.assertEqual((batched_out / "scored.jsonl").read_text(), (out / "scored.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
