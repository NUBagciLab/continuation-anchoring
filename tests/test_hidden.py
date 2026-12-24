"""Hidden states and value log-probabilities from a tiny fake model, with prompts of different lengths in one batch."""
import types
import unittest

import torch

from anchoring.hidden import ValueBackend, loader

VOCABULARY = 128


class Processor:
    """One token per character; pads on the right."""
    tokenizer = types.SimpleNamespace(pad_token_id=0, padding_side="left")

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "".join(f"<{m['role']}>" + "".join(c["text"] for c in m["content"]) for m in messages) + "<assistant>"

    def __call__(self, text, images, return_tensors, padding=False, padding_side=None):
        width = max(map(len, text))
        ids = torch.tensor([[ord(c) for c in t] + [0] * (width - len(t)) for t in text])
        return {"input_ids": ids, "attention_mask": (ids != 0).long()}


class FakeDecoderLayer(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.inner = torch.nn.Linear(size, size)

    def forward(self, hidden_states):
        return hidden_states + torch.tanh(self.inner(hidden_states)).cumsum(1) / 10


class Decoder(torch.nn.Module):
    def __init__(self, size, layers):
        super().__init__()
        self.embed = torch.nn.Embedding(VOCABULARY, size)
        self.layers = torch.nn.ModuleList(FakeDecoderLayer(size) for _ in range(layers))

    def forward(self, input_ids, attention_mask, use_cache):
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return types.SimpleNamespace(last_hidden_state=hidden)


class Model(torch.nn.Module):
    def __init__(self, size=8, layers=3):
        super().__init__()
        self.model, self.lm_head = Decoder(size, layers), torch.nn.Linear(size, VOCABULARY)
        text = types.SimpleNamespace(num_hidden_layers=layers, hidden_size=size)
        self.config = types.SimpleNamespace(text_config=text, get_text_config=lambda: text)


def backend():
    torch.manual_seed(0)
    result = ValueBackend.__new__(ValueBackend)
    result.torch, result.model, result.processor, result.device = torch, Model(), Processor(), torch.device("cpu")
    result.config = {"model": {"model_type": "qwen3_vl", "feature_dtype": "float32"}}
    result.setup_hooks()
    result.to_device = lambda inputs: dict(inputs)
    return result


def item(draft, value):
    """The value's tokens counted from the end of the prompt."""
    tail = len(draft) - draft.index(value)
    return {"id": draft, "turns": [{"role": "user", "text": "Q", "image": False}], "prefix": draft, "tail_ids": [ord(c) for c in draft],
            "value_tails": [tail], "digit_tails": [[tail - n for n in range(len(value))]]}


class HiddenStateTests(unittest.TestCase):
    ITEMS = [item("May: 38%\n", "38"), item("- December: 7%\nJanuary: 12%\n", "12")]

    def test_batched_and_single_states_agree(self):
        fake = backend()
        batched = fake.hidden_batch(self.ITEMS)
        for one, both in zip([fake.hidden_batch([i])[0] for i in self.ITEMS], batched):
            for position in ("value", "end"):
                self.assertEqual(both[position].shape, (4, 8))
                self.assertTrue(torch.allclose(torch.from_numpy(one[position]), torch.from_numpy(both[position]), atol=1e-5))
        features = {i["id"]: b for i, b in zip(self.ITEMS, batched)}
        self.assertEqual(loader(features, [{"key": i["id"]} for i in reversed(self.ITEMS)])("end", 2)[1].tolist(), batched[0]["end"][2].tolist())

    def test_value_log_probability(self):
        fake = backend()
        results = fake.value_batch(self.ITEMS)
        for entry, result in zip(self.ITEMS, results):
            text = "<user>Q<assistant>" + entry["prefix"]
            ids = torch.tensor([[ord(c) for c in text]])
            logp = torch.log_softmax(fake.model.lm_head(fake.model.model(ids, None, False).last_hidden_state), -1)[0]
            positions = [len(text) - t for t in entry["digit_tails"][0]]
            expected = sum(float(logp[p - 1, ids[0, p]]) for p in positions)
            self.assertAlmostEqual(result["values"][0]["logp"], expected, places=4)
            before = logp[positions[0] - 1]
            self.assertAlmostEqual(result["values"][0]["first_entropy"], float(-(before.exp() * before).sum()), places=4)

    def test_wrong_tokens_are_refused(self):
        with self.assertRaises(ValueError):
            backend().hidden_batch([{**self.ITEMS[0], "tail_ids": [1, 2, 3]}])


if __name__ == "__main__":
    unittest.main()
