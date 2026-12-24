"""Steering items and split, vector arithmetic, the layer hooks, configuration choice and comparisons."""
import sys
import types
import unittest

import numpy as np
import torch

from anchoring.probe import build_items
from anchoring.stages.steering import SteeringBackend, apply_step
from anchoring.steering import (ABLATIONS, ablation_bases, compare, gated, load_settings, metrics, orthonormal, paired_difference, select, split,
                                sweep_configs, without)
from tests.examples import FAMILIES, built

SETTINGS = load_settings()


class ItemTests(unittest.TestCase):
    def test_phrase_items_extend_the_own_draft(self):
        _, _, (records, _, _) = built()
        items, report = build_items(records, {f["family_id"]: f for f in FAMILIES}, SETTINGS["texts"], SETTINGS)
        own = {i["source_id"]: i for i in items if i["condition"] == "own_continue"}
        phrases = {"wait_inline": "Wait,", "next_inline": "Next,"}
        self.assertEqual({i["condition"] for i in items}, {"own_continue", "user_neutral", "wait_inline", "next_inline"})
        for item in items:
            if item["condition"] in phrases:
                self.assertTrue(item["prefix"].endswith(phrases[item["condition"]]))
                self.assertTrue(item["prefix"].startswith(own[item["source_id"]]["prefix"].rstrip()))
                self.assertEqual(item["placement_id"], own[item["source_id"]]["key"])

    def test_split_is_by_family_and_stable(self):
        items = [{"family_id": f"f{n}", "condition": c} for n in range(60) for c in ("own_continue", "user_neutral")]
        parts = split(items, SETTINGS)
        self.assertFalse(set(parts["dev"]) & set(parts["test"]))
        self.assertTrue(set(parts["sweep"]) <= set(parts["dev"]))
        self.assertEqual(len(parts["dev"]), 24)
        self.assertEqual(len(parts["test"]), 36)
        self.assertEqual(parts, split(list(reversed(items)), SETTINGS))


class VectorTests(unittest.TestCase):
    def test_paired_difference_cancels_family_offsets(self):
        rng = np.random.default_rng(0)
        rows, families, fixed = [], [], []
        for f in range(30):
            offset = rng.normal(size=5) * 10
            for outcome in (True, False):
                rows.append(offset + (np.eye(5)[0] if outcome else 0))
                families.append(f"f{f}")
                fixed.append(outcome)
        rows.append(np.full(5, 100.0))
        families.append("lonely")
        fixed.append(True)
        vector, pairs = paired_difference(np.array(rows), families, fixed)
        self.assertEqual(pairs, 30)
        self.assertTrue(np.allclose(vector, np.eye(5)[0]))

    def test_without_and_orthonormal(self):
        rng = np.random.default_rng(1)
        a, c = rng.normal(size=8), rng.normal(size=8)
        rest = without(c, a)
        self.assertAlmostEqual(float(rest @ a), 0.0, places=10)
        self.assertAlmostEqual(float(np.linalg.norm(rest)), float(np.linalg.norm(c)), places=10)
        basis = orthonormal([a, c, a + 2 * c])
        self.assertEqual(basis.shape, (8, 2))
        self.assertTrue(np.allclose(basis.T @ basis, np.eye(2)))

    def test_ablation_bases_are_orthonormal(self):
        rng = np.random.default_rng(2)
        end, value = rng.normal(size=8), rng.normal(size=8)
        vectors = {"A/user_neutral/end/3": end, "A/user_neutral/value/3": value, "ablate/user_neutral/3": orthonormal([end, value]),
                   "ablate_random/3": orthonormal([rng.normal(size=8), rng.normal(size=8)])}
        bases = ablation_bases(vectors, "user_neutral", 3)
        self.assertEqual(set(bases), set(ABLATIONS))
        for name, basis in bases.items():
            self.assertTrue(np.allclose(basis.T @ basis, np.eye(basis.shape[1])), name)
        self.assertTrue(np.allclose(bases["A_value"][:, 0] * np.linalg.norm(value), value))


class HookTests(unittest.TestCase):
    def test_apply_step(self):
        hidden = torch.zeros(2, 4, 3, dtype=torch.bfloat16)
        vector = torch.tensor([1.0, 2.0, 3.0])
        last = {"kind": "add", "mode": "last", "value": vector}
        out = apply_step(torch, hidden, last)
        self.assertTrue(torch.equal(out[:, -1].float(), vector.expand(2, 3)))
        self.assertEqual(float(out[:, :-1].abs().sum()), 0.0)
        step = torch.zeros(2, 1, 3, dtype=torch.bfloat16)
        self.assertEqual(float(apply_step(torch, step, last).abs().sum()), 0.0)
        self.assertTrue(torch.equal(apply_step(torch, step, {**last, "mode": "persistent"})[:, 0].float(), vector.expand(2, 3)))
        basis = torch.tensor([[1.0], [0.0], [0.0]])
        states = torch.tensor([[[1.0, 1.0, 1.0], [3.0, 2.0, 5.0]]])
        projected = apply_step(torch, states, {"kind": "project", "mode": None, "value": basis, "center": torch.tensor([7.0, 9.0, 9.0])})
        self.assertTrue(torch.equal(projected, torch.tensor([[[7.0, 1.0, 1.0], [7.0, 2.0, 5.0]]])))
        measure = {"kind": "measure", "sum": 0, "count": 0}
        self.assertIs(apply_step(torch, states, measure), states)
        apply_step(torch, states[:, :1], measure)
        self.assertEqual(measure["count"], 2)
        self.assertTrue(torch.equal(measure["sum"] / measure["count"], torch.tensor([2.0, 1.5, 3.0], dtype=torch.float64)))

    def backend(self, tuple_output):
        class FakeDecoderLayer(torch.nn.Module):
            def forward(self, hidden_states):
                out = hidden_states + 1
                return (out, None) if tuple_output else out

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = types.SimpleNamespace(text_config=types.SimpleNamespace(num_hidden_layers=3, hidden_size=2))
                self.layers = torch.nn.ModuleList([FakeDecoderLayer() for _ in range(3)])

            def forward(self, hidden):
                for layer in self.layers:
                    hidden = layer(hidden)
                    hidden = hidden[0] if isinstance(hidden, tuple) else hidden
                return hidden

        backend = SteeringBackend.__new__(SteeringBackend)
        backend.torch, backend.model, backend.device = torch, Model(), torch.device("cpu")
        layers = backend.setup_hooks()
        self.assertEqual(layers["states"], 4)
        return backend

    def test_plan_edits_one_state_and_capture_sees_it(self):
        for tuple_output in (False, True):
            backend = self.backend(tuple_output)
            prompt = torch.zeros(1, 3, 2)
            self.assertTrue(torch.equal(backend.model(prompt), torch.full((1, 3, 2), 3.0)))
            backend.plan = backend.add_plan(2, np.array([10.0, 0.0]), 0.5, "last")
            backend.gather = (torch.tensor([0, 0]), torch.tensor([0, 2]))
            out = backend.model(prompt)
            states = torch.stack(backend.captured)
            backend.plan, backend.gather, backend.captured = {}, None, []
            self.assertEqual(states.shape, (4, 2, 2))
            self.assertEqual(states[:, 1, 0].tolist(), [0.0, 1.0, 7.0, 8.0])
            self.assertEqual(states[:, 0, 0].tolist(), [0.0, 1.0, 2.0, 3.0])
            self.assertEqual(out[0, :, 0].tolist(), [3.0, 3.0, 8.0])
            self.assertEqual(backend.model(prompt)[0, :, 0].tolist(), [3.0, 3.0, 3.0])

    def test_out_of_memory_halves_the_batch_after_the_failed_attempt_is_released(self):
        backend = SteeringBackend.__new__(SteeringBackend)
        backend.torch = torch
        sizes = []

        def run(group, limit, sampling):
            sizes.append(len(group))
            self.assertIsNone(sys.exc_info()[1])
            if len(group) > 2:
                raise torch.cuda.OutOfMemoryError("full")
            return [{"raw_text": item["id"]} for item in group]

        backend._generate_batch = run
        items = [{"id": str(i), "turns": [{"role": "user", "content": "q", "image": "x.png"}]} for i in range(8)]
        self.assertEqual([r["raw_text"] for r in backend.generate_batch(items, 10)], [i["id"] for i in items])
        self.assertEqual((sizes[:3], backend.max_batch), ([8, 4, 2], 2))
        sizes.clear()
        backend.generate_batch(items[:5], 10)
        self.assertEqual(sizes, [2, 2, 1])
        backend._generate_batch = lambda group, limit, sampling: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("full"))
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            backend.generate_batch(items[:1], 10)


class SelectionTests(unittest.TestCase):
    def test_sweep_and_select(self):
        configs = sweep_configs(SETTINGS, [4, 8], ["A", "C"])
        self.assertEqual(len(configs), 1 + 2 * 2 * sum(len(v) for v in SETTINGS["sweep"]["modes"].values()))
        results = {c["name"]: {"balanced": 0.6, "parsed": 1.0} for c in configs}
        results["none"]["balanced"] = None
        results["C_persistent_s8_a2"] = {"balanced": 0.9, "parsed": 0.5}
        results["C_persistent_s4_a1"] = {"balanced": 0.8, "parsed": 0.95}
        chosen = select(results, configs, 0.9)
        self.assertEqual(chosen["C"]["name"], "C_persistent_s4_a1")
        self.assertEqual(chosen["A"]["name"], "A_last_s4_a2")
        self.assertTrue(chosen["C"]["parseable"])


class OutcomeTests(unittest.TestCase):
    def rows(self, correct_bad, correct_good, families=20):
        out = []
        for f in range(families):
            for supported, value in ((False, correct_bad), (True, correct_good)):
                out.append({"id": f"{f}-{supported}", "family_id": f"f{f}", "prefix_supported": supported, "correct": value(f),
                            "final_answer": "1", "truncated": False, "repeats_prefix_answer": False, "doubt": False, "new_tokens": 10})
        return out

    def test_metrics_gate_and_compare(self):
        base = self.rows(lambda f: f % 2 == 0, lambda f: True)
        steered = self.rows(lambda f: True, lambda f: f % 4 != 0)
        m = metrics(steered)
        self.assertEqual((m["recovery"], m["retention"], m["balanced"]), (1.0, 0.75, 0.875))
        scores = {r["id"]: (0.9 if not r["prefix_supported"] else 0.1) for r in base}
        combined = gated(steered, base, scores)
        self.assertEqual((metrics(combined)["recovery"], metrics(combined)["retention"]), (1.0, 1.0))
        result = compare({"none": base, "steer": steered, "gated": combined}, "none", 200, 3)
        self.assertAlmostEqual(result["steer"]["recovery"]["estimate"], 0.5)
        self.assertAlmostEqual(result["steer"]["retention"]["estimate"], -0.25)
        self.assertAlmostEqual(result["gated"]["balanced"]["estimate"], 0.25)
        low, high = result["steer"]["recovery"]["ci95"]
        self.assertTrue(low <= 0.5 <= high)


if __name__ == "__main__":
    unittest.main()
