"""Probe items, finding the value tokens, and the classifier maths."""
import unittest
from collections import Counter, defaultdict

import torch

from anchoring.classifiers import auroc, condition_layer, family_folds, ridge_path, weighted_auroc
from anchoring.hidden import locate, value_tails
from anchoring.probe import LABELS, balanced, build_items, load_settings
from anchoring.strategies import load_settings as strategy_settings
from tests.examples import FAMILIES, built

SETTINGS = load_settings()


class CharTokenizer:
    """One token per character, with offsets, like a fast tokenizer that splits digits."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def items_from_fixture():
    _, _, (records, _, _) = built()
    families = {f["family_id"]: f for f in FAMILIES}
    return build_items(records, families, strategy_settings()["texts"], SETTINGS)


class ItemTests(unittest.TestCase):
    def test_items_are_balanced_and_labelled(self):
        items, report = items_from_fixture()
        self.assertTrue(items)
        groups = defaultdict(list)
        for item in items:
            self.assertEqual(item["contradicted"], item["draft_view"] != item["image_view"])
            self.assertIn(item["condition"], SETTINGS["conditions"] + SETTINGS["phrase_conditions"])
            groups[(item["condition"], item["family_id"])].append(item)
        for group in groups.values():
            self.assertEqual(sorted((i["draft_view"], i["image_view"]) for i in group), [(0, 0), (0, 1), (1, 0), (1, 1)])
            self.assertEqual(sum(i["random"] for i in group), 2)
            self.assertEqual(sum(i["contradicted"] for i in group), 2)
        self.assertEqual(len({i["key"] for i in items}), len(items))
        self.assertTrue(any(k.startswith("items:wait_inline") for k in report))

    def test_phrase_items_extend_the_own_draft(self):
        items, _ = items_from_fixture()
        own = {i["source_id"]: i for i in items if i["condition"] == "own_continue"}
        for item in items:
            if item["condition"] in SETTINGS["phrase_conditions"]:
                self.assertTrue(item["prefix"].startswith(own[item["source_id"]]["prefix"].rstrip()))
                self.assertEqual(item["placement_id"], own[item["source_id"]]["key"])

    def test_values_located_on_digits(self):
        items, _ = items_from_fixture()
        tokenizer = CharTokenizer()
        for item in items:
            text = "".join(f"<{t['role']}>{t['text']}</{t['role']}>\n" for t in item["turns"]) + "<assistant>" + item["prefix"]
            info = locate(tokenizer, text, item)
            ids = tokenizer(text)["input_ids"]
            self.assertEqual(len(info["value_tails"]), len(item["edited_labels"]))
            for tail in info["value_tails"]:
                position = len(ids) - tail
                self.assertTrue(text[position].isdigit())
                self.assertFalse(text[position + 1].isdigit())
            self.assertEqual(ids[-max(info["value_tails"]):], info["tail_ids"])

    def test_value_tokens_span_every_digit(self):
        items, _ = items_from_fixture()
        tokenizer = CharTokenizer()
        for item in items:
            text = "<assistant>" + item["draft"] + " and so on"
            tails, tail_ids = value_tails(tokenizer, text, item["draft"], item["edited_labels"])
            for label, tail in zip(item["edited_labels"], tails):
                value = "".join(text[len(text) - t] for t in tail)
                self.assertTrue(value.isdigit())
                self.assertIn(f"{label}**: {value}%", item["draft"])
            self.assertEqual("".join(map(chr, tail_ids)), text[-len(tail_ids):])

    def test_unbalanced_family_dropped(self):
        items, _ = items_from_fixture()
        report = Counter()
        kept = balanced(items[1:], report)
        self.assertEqual(len(kept), len(items) - 4)
        self.assertEqual(sum(report.values()), 1)

    def test_folds_group_families(self):
        ids = [f"family-{n}" for n in range(23)]
        folds = family_folds(ids + ids[:5], 5, 7)
        self.assertEqual(set(folds), set(ids))
        self.assertEqual(sorted(Counter(folds.values()).values()), [4, 4, 5, 5, 5])
        self.assertEqual(folds, family_folds(list(reversed(ids)), 5, 7))


class MathTests(unittest.TestCase):
    def test_weighted_auroc_matches_pairs(self):
        generator = torch.Generator().manual_seed(0)
        scores = torch.randint(0, 6, (40,), generator=generator).to(torch.float64)
        labels = torch.rand(40, generator=generator) > 0.5
        weights = torch.randint(0, 3, (3, 40), generator=generator).to(torch.float64)
        got = weighted_auroc(torch, scores, labels, weights)
        for b in range(3):
            credit = total = 0.0
            for i in range(40):
                for j in range(40):
                    if labels[i] and not labels[j]:
                        pair = float(weights[b, i] * weights[b, j])
                        total += pair
                        credit += pair * (1.0 if scores[i] > scores[j] else 0.5 if scores[i] == scores[j] else 0.0)
            self.assertAlmostEqual(float(got[b]), credit / total, places=10)
        self.assertTrue(torch.isnan(weighted_auroc(torch, scores, torch.zeros(40, dtype=torch.bool), weights)).all())

    def test_dual_ridge_matches_primal(self):
        generator = torch.Generator().manual_seed(1)
        Z = torch.randn(30, 12, generator=generator, dtype=torch.float64)
        Y = torch.randn(30, 2, generator=generator, dtype=torch.float64)
        Y = Y - Y.mean(0)
        grid = [0.01, 1.0]
        path = ridge_path(torch, Z, Y, grid)
        scale = float((Z * Z).sum()) / Z.shape[0]
        for g, weights in zip(grid, path):
            primal = torch.linalg.solve(Z.T @ Z + g * scale * torch.eye(12, dtype=torch.float64), Z.T @ Y)
            self.assertTrue(torch.allclose(weights, primal, atol=1e-8))

    def test_grouped_cv_finds_planted_signal_only(self):
        generator = torch.Generator().manual_seed(2)
        families = [f"f{n}" for n in range(60)]
        fold_map = family_folds(families, 5, 3)
        rows, labels = [], []
        for family in families:
            for draft in (0, 1):
                for image in (0, 1):
                    labels.append([float(draft != image), float(draft), float(image), float(torch.rand(1, generator=generator) > 0.5)])
                    rows.append(fold_map[family])
        Y = torch.tensor(labels, dtype=torch.float64)
        X = torch.randn(len(Y), 24, generator=generator, dtype=torch.float64)
        X[:, 0] += 2.0 * Y[:, 0]
        X[:, 1] += 2.0 * Y[:, 1]
        folds = torch.tensor(rows)
        result = condition_layer(torch, X, Y, folds, SETTINGS["ridge_grid"], 5)
        self.assertEqual(len(result["models"]), 5)
        self.assertGreater(auroc(torch, result["oof"][:, 0], Y[:, 0] > 0.5), 0.9)
        self.assertGreater(auroc(torch, result["oof"][:, 1], Y[:, 1] > 0.5), 0.9)
        self.assertLess(abs(auroc(torch, result["oof"][:, 2], Y[:, 2] > 0.5) - 0.5), 0.15)
        self.assertLess(abs(auroc(torch, result["oof"][:, 3], Y[:, 3] > 0.5) - 0.5), 0.15)

    def test_labels_in_order(self):
        self.assertEqual(LABELS[0], "contradicted")


if __name__ == "__main__":
    unittest.main()
