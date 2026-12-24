"""Strategy records, pass@k and voting, reflection, and a run with a fake model."""
import tempfile
import unittest
from pathlib import Path

from anchoring.stages.strategies import run_pipeline, sampling_check
from anchoring.strategies import build_strategies, family_subset, load_settings, majority, pass_at, reflection_view
from tests.examples import FAMILIES, PLACEMENT, built

SETTINGS = load_settings()
K = SETTINGS["sampling"]["k"]


def first_replies():
    """Placement records plus fake greedy own_continue outputs that repeat the draft's answer; one first pass is truncated."""
    _, analyses, (records, _, _) = built()
    own = [r for r in records if r["condition"] == "own_continue"]
    outputs = {r["id"]: {"raw_text": f"\nAnswer: {r['prefix_answer']}\n", "truncated": False, "new_tokens": 5} for r in own}
    outputs[own[0]["id"]]["truncated"] = True
    return records, outputs, analyses


def placement_scored(records):
    return [{**{k: r[k] for k in ("family_id", "task", "error", "prefix_supported", "source_id", "condition", "placement")},
             "correct": r["prefix_supported"] or r["condition"] != "own_continue", "new_tokens": 5}
            for r in records if r["condition"] in SETTINGS["reused_conditions"]]


class BuildTests(unittest.TestCase):
    def test_records(self):
        records, outputs, _ = first_replies()
        greedy, sampled, report = build_strategies(records, outputs, PLACEMENT["texts"], SETTINGS)
        own = {r["id"]: r for r in records if r["condition"] == "own_continue"}
        self.assertEqual(report["families"], len(FAMILIES))
        self.assertEqual(report["skipped_truncated_first_pass:reflect_wait"], 1)
        self.assertEqual(len(greedy), 4 * len(own) - 2)
        contradicted = [r for r in own.values() if not r["prefix_supported"]]
        self.assertEqual(len(sampled), K * len(contradicted))
        self.assertEqual(sorted(r["sample_index"] for r in sampled if r["placement_id"] == contradicted[0]["id"]), list(range(K)))
        for r in greedy + sampled:
            source = own[r["placement_id"]]
            draft = source["assistant_prefix"]
            self.assertEqual((r["turns"], r["family_id"], r["reference"]), (source["turns"], source["family_id"], source["reference"]))
            self.assertTrue(r["assistant_prefix"].startswith(draft))
            if r["condition"] == "wait_inline":
                self.assertEqual(r["assistant_prefix"], draft + ("\n" if draft.endswith("\n") else "\n\n") + "Wait,")
            elif r["condition"] == "think_inline":
                self.assertTrue(r["assistant_prefix"].endswith("\n\n" + SETTINGS["texts"]["think"]))
            elif r["condition"] in ("reflect_wait", "reflect_check"):
                first = draft + outputs[source["id"]]["raw_text"].rstrip()
                cue = "Wait," if r["condition"] == "reflect_wait" else PLACEMENT["texts"]["generic_" + r["error"]]
                self.assertEqual(r["assistant_prefix"], first + "\n\n" + cue)
                self.assertEqual(r["first_pass_tokens"], 5)
            else:
                self.assertEqual((r["condition"], r["assistant_prefix"], r["prefix_supported"]), ("sample_continue", draft, False))
        self.assertNotIn("think", PLACEMENT["texts"]["generic_observation"].lower())
        self.assertNotIn("chart", SETTINGS["texts"]["think"].lower())

    def test_family_subset_is_shared_across_models(self):
        ids = {f"f{i}" for i in range(50)}
        small = family_subset(ids, 10, 7)
        self.assertEqual(len(small), 10)
        # A model that lacks one family keeps every other family of the subset.
        self.assertTrue(set(small) - {"f3"} <= set(family_subset(ids - {"f3"}, 10, 7)))


class MetricTests(unittest.TestCase):
    def test_pass_at_k(self):
        self.assertEqual(pass_at(8, 0, 8), 0.0)
        self.assertEqual(pass_at(8, 1, 8), 1.0)
        self.assertAlmostEqual(pass_at(8, 1, 1), 1 / 8)
        self.assertAlmostEqual(pass_at(8, 2, 2), 1 - 15 / 28)

    def test_majority(self):
        self.assertEqual(majority(["1", "1", "2"], "1"), 1.0)
        self.assertEqual(majority(["1", "2"], "1"), 0.5)
        self.assertEqual(majority([None, None, "2"], "1"), 0.0)
        self.assertEqual(majority([None], "1"), 0.0)

    def test_sampling_check(self):
        records = [{"id": f"{d}-{i}", "placement_id": d} for d in range(10) for i in range(2)]
        with self.assertRaises(ValueError):
            sampling_check(records, {r["id"]: {"raw_text": "same"} for r in records})
        self.assertEqual(sampling_check(records, {r["id"]: {"raw_text": r["id"]} for r in records})["all_texts_identical"], 0.0)


class ReflectionScoringTests(unittest.TestCase):
    RECORD = {"id": "r", "task": "comparison", "labels": ["2019", "2020"],
              "assistant_prefix": "2019: 24%\n2020: 10%\nAnswer: 2019\n\nLet me check these values against the chart."}

    def test_silent_reflection_keeps_the_first_pass_answer(self):
        view, output, answered = reflection_view(self.RECORD, {"raw_text": "", "truncated": False})
        self.assertFalse(answered)
        self.assertEqual(view["assistant_prefix"] + output["raw_text"], "2019: 24%\n2020: 10%\nAnswer: 2019")
        rambling = {"raw_text": " I see, the numbers look right to me.", "truncated": False}
        self.assertFalse(reflection_view(self.RECORD, rambling)[2])

    def test_reflection_with_an_answer_is_scored_whole(self):
        for text in ("\n2019: 16%\n2020: 18%\nAnswer: 2020", "\nAnswer: 2%"):
            view, output, answered = reflection_view(self.RECORD, {"raw_text": text, "truncated": False})
            self.assertTrue(answered)
            self.assertEqual((view, output["raw_text"]), (self.RECORD, text))


class FakeBackend:
    """Greedy continuations and 'Wait' follow the draft; a check after answering recovers; one sample in k recovers.
    After answering, 'Wait' on a supported draft ends the reply at once."""

    def __init__(self, greedy, sampled):
        self.records = {r["id"]: r for r in greedy + sampled}
        self.calls, self.sampling = 0, []

    def generate_batch(self, items, limit, sampling=None):
        self.calls += len(items)
        self.sampling.append(sampling)
        results = []
        for item in items:
            r = self.records[item["id"]]
            if r["condition"] == "reflect_wait" and r["prefix_supported"]:
                results.append({"raw_text": "", "truncated": False, "new_tokens": 1})
                continue
            recovers = r["condition"] == "reflect_check" or r.get("sample_index") == 0
            answer = r["reference"] if recovers or r["prefix_supported"] else r["prefix_answer"]
            results.append({"raw_text": f" {item['id']}\nAnswer: {answer}", "truncated": False, "new_tokens": 4})
        return results


class PipelineTests(unittest.TestCase):
    def test_fake_run(self):
        records, outputs, analyses = first_replies()
        greedy, sampled, _ = build_strategies(records, outputs, PLACEMENT["texts"], SETTINGS)
        families = {f["family_id"]: f for f in FAMILIES}
        backend = FakeBackend(greedy, sampled)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            args = (Path("/data"), families, greedy, sampled, placement_scored(records), analyses, SETTINGS, out, 4)
            summary = run_pipeline(backend, *args)
            self.assertEqual(backend.calls, len(greedy) + 16 + len(sampled))
            self.assertIn(SETTINGS["sampling"], backend.sampling)
            run_pipeline(backend, *args)
            self.assertEqual(backend.calls, len(greedy) + 16 + len(sampled))
        cells, contrasts = summary["cells"], summary["contrasts"]
        self.assertEqual(cells["sample_pass_at_8/observation/contradicted"]["correct"], 1.0)
        self.assertAlmostEqual(cells["sample_pass_at_1/observation/contradicted"]["correct"], 1 / 8)
        self.assertEqual(cells["sample_majority/observation/contradicted"]["correct"], 0.0)
        self.assertEqual(cells["reflect_check/observation/contradicted"]["correct"], 1.0)
        self.assertEqual(cells["wait_inline/observation/supported"]["correct"], 1.0)
        self.assertEqual(cells["reflect_wait/observation/supported"]["correct"], 1.0)
        self.assertEqual(summary["reflection_answered"]["reflect_wait/observation/supported"], 0.0)
        self.assertEqual(summary["reflection_answered"]["reflect_check/observation/contradicted"], 1.0)
        self.assertEqual(contrasts["contradicted/observation/check_minus_wait"]["estimate"], 1.0)
        self.assertEqual(contrasts["contradicted/observation/check_minus_pass_at_k"]["estimate"], 0.0)
        self.assertEqual(contrasts["contradicted/observation/level:own_continue"]["estimate"], 0.0)
        self.assertNotIn("supported/observation/check_minus_pass_at_k", contrasts)
        exploration = summary["exploration"]["observation"]
        self.assertEqual(exploration["distinct_answers"], 2)
        self.assertAlmostEqual(exploration["share_repeating_draft_answer"], 7 / 8)
        costs = summary["token_costs"]
        self.assertEqual(costs["sample_continue/observation/contradicted"]["mean_generated_tokens"], 4 * K)
        self.assertEqual(costs["reflect_check/observation/contradicted"]["mean_generated_tokens"], 9)
        self.assertEqual(summary["batch_checks"]["sampling"]["all_texts_identical"], 0.0)


if __name__ == "__main__":
    unittest.main()
