"""A clean paid gateway process needs the broker token from its existing environment file."""
import json
import os
import secrets

import pytest

from scripts.run_lab_arena_service import load_scoped_environment


@pytest.mark.parametrize("as_json", [True, False])
@pytest.mark.parametrize(("enabled", "consumer", "loaded"), [
    (True, True, True), (False, True, False), (True, False, False),
])
def test_only_enabled_trusted_consumer_loads_vault_caller(tmp_path, monkeypatch, as_json, enabled, consumer, loaded):
    secret = secrets.token_hex(32)
    key = "LEAD_ORDER_VAULT_CALLER_TOKEN"
    values = {"LAB_ARENA_STANDING_VAULT": "1" if enabled else "0", key: secret,
              "OPENROUTER_API_KEY": secrets.token_hex(19), "DEEPLINE_API_KEY": secrets.token_hex(18)}
    for name in values:
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "gateway.env"
    config.write_text(json.dumps(values) if as_json else "\n".join(f"{n}={v}" for n, v in values.items()))
    if consumer:
        load_scoped_environment(config, vault_caller=True)
    else:
        load_scoped_environment(config)
    assert (os.environ.get(key) == secret) is loaded
    assert not os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("DEEPLINE_API_KEY")
    assert os.environ["LAB_ARENA_STANDING_VAULT"] == values["LAB_ARENA_STANDING_VAULT"]
    # Restore all values that the environment file created outside monkeypatch.
    for name in ("LAB_ARENA_STANDING_VAULT", key):
        os.environ.pop(name, None)
