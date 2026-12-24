"""Prompt rendering, reply prefixes, padding and batching, without a model."""
import types
import unittest

from anchoring.backend import (by_modality, candidate_tails, prepare_continuation, render, render_turns, right_padded, right_padded_inputs,
                               turn_prefix_tokens)
from anchoring.models import model_config, model_slugs


class Tokenizer:
    pad_token_id = 0
    padding_side = "left"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


class Processor:
    tokenizer = Tokenizer()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        turns = "".join(f"<{m['role']}>" + "".join("<image>" if c["type"] == "image" else c["text"] for c in m["content"]) + "</>\n" for m in messages)
        return turns + "<assistant>"

    def __call__(self, text, images, return_tensors, padding=False, padding_side=None):
        width = max(len(t) for t in text)
        mask = [[1] * len(t) + [0] * (width - len(t)) for t in text]
        if padding_side != "right":
            mask = [row[::-1] for row in mask]
        return {"input_ids": types.SimpleNamespace(shape=(len(text), width)), "attention_mask": types.SimpleNamespace(tolist=lambda: mask)}


class IgnoresPaddingSide(Processor):
    """Like InternVL's processor: pads left whatever the tokenizer or the call asks for."""

    def __call__(self, text, images, return_tensors, padding=False, padding_side=None):
        return super().__call__(text, images, return_tensors, padding)


class RenderTests(unittest.TestCase):
    def test_single_turn_render_is_unchanged_and_history_is_kept(self):
        processor = Processor()
        self.assertEqual(render(processor, "Q", "July: 3%\n"), "<user><image>Q</>\n<assistant>July: 3%\n")
        turns = [{"role": "user", "text": "Q", "image": True}, {"role": "assistant", "text": "July: 3%\n"}, {"role": "user", "text": "Go on."}]
        self.assertEqual(render_turns(processor, turns), "<user><image>Q</>\n<assistant>July: 3%\n</>\n<user>Go on.</>\n<assistant>")
        self.assertEqual(turn_prefix_tokens(processor, turns, "A:"), 2)
        with self.assertRaises(ValueError):
            render_turns(processor, turns[:2])

    def test_scoring_batches_must_be_right_padded(self):
        self.assertTrue(right_padded([[1, 1, 0], [1, 1, 1]]))
        self.assertFalse(right_padded([[0, 1, 1], [1, 1, 1]]))
        self.assertFalse(right_padded([[1, 0, 1]]))
        self.assertEqual(right_padded_inputs(Processor(), ["ab", "abcd"], None)["attention_mask"].tolist(), [[1, 1, 0, 0], [1, 1, 1, 1]])
        with self.assertRaises(ValueError):
            right_padded_inputs(IgnoresPaddingSide(), ["ab", "abcd"], None)

    def test_candidate_tails(self):
        self.assertEqual(candidate_tails([1, 2, 3, 4], [1, 2, 5, 4]), (2, 4, 4))
        with self.assertRaises(ValueError):
            candidate_tails([1, 2], [1, 2, 3])

    def test_image_and_text_prompts_are_batched_apart_in_order(self):
        image = {"turns": [{"role": "user", "text": "a", "image": True}]}
        text = {"turns": [{"role": "user", "text": "b", "image": False}]}
        calls = []

        def run(group):
            calls.append(len(group))
            return [item["turns"][0]["text"] for item in group]
        self.assertEqual(by_modality([image, text, image, text, text], run), ["a", "b", "a", "b", "b"])
        self.assertEqual(sorted(calls), [2, 3])


class TemplateTests(unittest.TestCase):
    def test_prefix_boundary_is_enforced(self):
        class Tokenizer:
            def __init__(self, merge):
                self.merge = merge
            def __call__(self, text, add_special_tokens=False):
                pieces = text.replace("assistant\nJ", "assistant\u2063J") if self.merge else text
                return {"input_ids": [ord(c) for c in pieces]}

        class Processor:
            def __init__(self, merge):
                self.tokenizer = Tokenizer(merge)
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "user: " + messages[0]["content"][1]["text"] + "\nassistant\n"
            def __call__(self, text, images, return_tensors):
                return {"input_ids": text}

        _, info = prepare_continuation(Processor(False), None, "Q", "July: 37%\n", "qwen3_vl")
        self.assertEqual(info["prefix_tokens"], len("July: 37%\n"))
        with self.assertRaises(ValueError):
            prepare_continuation(Processor(True), None, "Q", "July: 37%\n", "qwen3_vl")

    def test_every_model_config_builds(self):
        self.assertEqual(len(model_slugs()), 9)
        for slug in model_slugs():
            config = model_config(slug)
            self.assertEqual(config["model"]["slug"], slug)
            self.assertEqual(len(config["model"]["revision"]), 40)
            self.assertIn("trace_instruction", config["drafts"])


if __name__ == "__main__":
    unittest.main()
