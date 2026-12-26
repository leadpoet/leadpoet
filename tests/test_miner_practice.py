"""No model downloads. Exercise the optional miner runtime with dummy tensors."""

import hashlib
from types import SimpleNamespace

import pytest

from tools.miner_training import practice as p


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

        def forward(self, input_ids, **kwargs):
            ones = torch.ones((*input_ids.shape, 8))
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
