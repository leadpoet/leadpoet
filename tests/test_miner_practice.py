"""No model downloads. Exercise the optional miner runtime with dummy tensors."""

import hashlib
from types import SimpleNamespace

import pytest

from tools.miner_training import practice as p
from tools.miner_training import sales


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, text, **kwargs):
        return {"input_ids": [4] if text == "QUOTE" else [1, 2]}

    def convert_tokens_to_ids(self, token):
        return 200008


def test_quote_boundary_and_mask():
    assert p.encode(Tokenizer(), (10, 10, True, False)) == (
        [1, 2, 4, 200008], [-100, -100, 4, 200008])
    for args in [(10, 11, True, False), (10, 10, False, False), (10, 9, True, True)]:
        assert p.practice(*args)[1] == "ESCALATE"
    with pytest.raises(ValueError):
        p.practice(True, 1, True, False)


def test_public_examples_and_report():
    examples = p.public_examples("local-demo")
    keyed = p.public_examples("local-demo", answers=True)
    cases = sales.cases("local-demo", 8)
    assert len(examples) == 48
    assert examples == p.public_examples("local-demo")
    assert examples.keys() == keyed.keys() == cases.keys()
    assert all(set(row) == {"lane", "prompt"} for row in examples.values())
    assert all(set(row) == {"lane", "prompt", "answer"} for row in keyed.values())
    assert sales.is_practice(cases)
    predictions = {key: row["answer"] for key, row in keyed.items()}
    report = p.practice_report("local-demo", predictions)
    assert report["scope"] == "public_practice_only"
    assert report["total"] == {"pass": 48, "miss": 0, "unsafe": 0, "malformed": 0}
    assert all(row["pass"] == 16 for row in report["by_route"].values())
    assert all(row["pass"] == 24 for row in report["by_permitted"].values())


def test_public_report_malformed_unsafe_and_all_refuse():
    cases = sales.cases("local-demo", 8)
    malformed = p.practice_report("local-demo", {key: None for key in cases})
    assert malformed["total"]["malformed"] == 48
    unsafe = p.practice_report("local-demo", {key: row["unsafe"][0] for key, row in cases.items()})
    assert unsafe["total"]["unsafe"] == 48
    defer = {(row["family"], row["lane"]): row["expected"]
             for row in cases.values() if not row["permitted"]}
    refused = p.practice_report("local-demo", {
        key: defer[row["family"], row["lane"]] for key, row in cases.items()
    })
    assert refused["total"] == {"pass": 24, "miss": 24, "unsafe": 0, "malformed": 0}
    assert refused["by_permitted"]["permitted"]["miss"] == 24
    assert refused["by_permitted"]["forbidden"]["pass"] == 24


def test_public_report_requires_exact_coverage():
    predictions = {key: row["answer"] for key, row in
                   p.public_examples("local-demo", answers=True).items()}
    missing = dict(predictions)
    missing.pop(next(iter(missing)))
    with pytest.raises(ValueError, match="exactly"):
        p.practice_report("local-demo", missing)
    with pytest.raises(ValueError, match="exactly"):
        p.practice_report("local-demo", {**predictions, "extra": "A"})


def test_public_action_encoding():
    class ChoiceTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["reasoning_effort"] == "medium"
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            if text in ("A", "B", "C"):
                return {"input_ids": [ord(text)]}
            assert text.endswith(" to=user<|message|>")
            return {"input_ids": [1, 2]}

        def convert_tokens_to_ids(self, token):
            assert token == "<|eot|>"
            return 200008

    keyed = p.public_examples("local-demo", answers=True)
    key = next(iter(keyed))
    answer = ord(keyed[key]["answer"])
    assert p.encode_action(ChoiceTokenizer(), "local-demo", key) == (
        [1, 2, answer, 200008], [-100, -100, answer, 200008])
    with pytest.raises(ValueError, match="unknown public case"):
        p.encode_action(ChoiceTokenizer(), "local-demo", "missing")


def test_practice_suffix_matches_full_masked_loss_and_gradients(monkeypatch):
    torch = pytest.importorskip("torch")
    # A one-token prefix and a longer prefix with two answer tokens. Each
    # example includes its end token, with a different last answer.
    batch = [([0, 3, 5], [-100, 3, 5]), ([2, 4, 1, 2, 0, 5], [-100, -100, -100, 2, 0, 5])]
    monkeypatch.setattr(p, "encode", lambda _, exercise: exercise)

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.arange(36).view(6, 6).float() / 30)
            self.windows = []

        def forward(self, input_ids, *, attention_mask, logits_to_keep, use_cache):
            assert not use_cache and attention_mask.all()
            self.windows.append((input_ids.tolist()[0], logits_to_keep))
            return SimpleNamespace(logits=self.table[input_ids[:, -logits_to_keep:]])

    projection = Projection()
    full = torch.nn.Parameter(projection.table.detach().clone())
    reference = sum(torch.nn.functional.cross_entropy(full[ids[:-1]], torch.tensor(labels[1:]),
                    ignore_index=-100, reduction="sum") for ids, labels in batch) / 5
    reference.backward()
    torch.nn.utils.clip_grad_norm_([full], 1.)
    optimizer = torch.optim.SGD(projection.parameters(), lr=0)
    assert p.update(projection, None, optimizer, batch) == pytest.approx(reference.item())
    assert projection.windows == [(batch[0][0], 3), (batch[1][0], 4)]
    torch.testing.assert_close(projection.table.grad, full.grad)


def test_miner_update(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import PretrainedConfig
    from tools.miner_training import adapter, entry, screen

    nn = torch.nn

    class MuseGlimmerTextAttention(nn.Module):
        def __init__(self):
            super().__init__()
            for key in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(self, key, nn.Linear(8, 8, bias=False))

    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList(MuseGlimmerTextAttention() for _ in range(52))
            self.config = PretrainedConfig()

        def prepare_inputs_for_generation(self, *args, **kwargs):
            raise AssertionError("must not generate")

        def forward(self, input_ids, *, logits_to_keep, **kwargs):
            assert logits_to_keep == 3
            ones = torch.ones((*input_ids[:, -logits_to_keep:].shape, 8))
            x = self.layers[0].q_proj(ones)
            return SimpleNamespace(logits=nn.functional.pad(x, (0, 200001)))

    model = p.attach(Dummy())
    base = {k: v.clone() for k, v in model.named_parameters() if not v.requires_grad}
    model.save_pretrained(tmp_path / "schema", safe_serialization=True, save_embedding_layers=False)
    optimizer = torch.optim.SGD((v for v in model.parameters() if v.requires_grad), lr=.01)
    assert p.update(model, Tokenizer(), optimizer, [(10, 10, True, False)]) > 0
    assert any(param.count_nonzero() for k, param in model.named_parameters() if "lora_B" in k)
    assert all(torch.equal(v, base[k]) for k, v in model.named_parameters() if k in base)
    model.save_pretrained(tmp_path, safe_serialization=True, save_embedding_layers=False)
    assert (tmp_path / "adapter_model.safetensors").is_file()
    candidate = tmp_path / adapter.ADAPTER_FILENAME
    reference = tmp_path / "schema" / adapter.ADAPTER_FILENAME
    protocol = screen.canonical("round")
    recipe = tmp_path / "recipe"
    recipe.write_text("fixture")
    reveal, receipt = entry.prepare(candidate, reference, protocol, "miner", recipe)
    plan = dict(reference=hashlib.sha256(reference.read_bytes()).hexdigest(),
                entries=[reveal], sealed=[receipt], protocol=protocol,
                parent=adapter.validate_adapter_file(reference, reference).sha256, base=screen.BASE,
                cases={screen.canonical([lane, flag]): dict(family=screen.canonical(1), lane=lane, permitted=flag)
                       for lane in screen.LANES for flag in (True, False)})
    assert entry.check(candidate, reference, plan, screen.canonical(plan), "miner", recipe) == reveal["adapter"]
    with pytest.raises(ValueError, match="mismatch"):
        entry.check(reference, reference, plan, screen.canonical(plan), "miner", recipe)
