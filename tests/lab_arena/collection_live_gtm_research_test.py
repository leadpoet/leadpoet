"""Tests for Phala TDX vault activation CLI, live_gtm_research standing pool, V4 chain grader, and multi-round bf16 checkpoints."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

from bittensor_wallet import Keypair
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from lab_arena import (
    collection_cli,
    collection_experiment as xp,
    collection_intake as intake,
    collection_pool as pool_mod,
    collection_programs as v3,
    collection_vault,
    contracts,
    miner_cli,
)
from lab_arena.collection_checkpoint import prepare_student_source, validate_student_source
from lab_arena.collection_node_runs import RESTATEMENTS, node_trajectory, verified_restatements
from lab_arena.service import ArenaService, ServiceError
from lead_order_vault import chain, envelope as env, trust
from lead_order_vault.vault import UpstreamResponse, Vault
from scripts import collection_program_schedule as schedule
from scripts import deploy_lead_order_vault as deploy_cli
from scripts import freeze_sales_sandbox as freeze
from scripts.prepare_collection_experiment import sign, store_private_json
from tests.lab_arena.collection_inkling_and_standing_test import (
    _make_dossier,
    _mock_native_sources,
    _student_row,
)
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.sales_training_freeze_test import row as freeze_row
from tests.lead_order_vault.vault_test import (
    APP_ID,
    COMPOSE_HASH,
    DEPLOYMENT,
    ENCRYPTION,
    KMS_ROOT,
    RECEIPTS,
    TOKEN,
    _base,
    _compressed,
    _identity,
)


# ---------------------------------------------------------------------------
# 1. Turnkey Phala TEE Vault Activation & Verification CLI
# ---------------------------------------------------------------------------


def test_deploy_vault_cli_compose_hash_status_and_offline_activate(tmp_path, capsys):
    rc = deploy_cli.main(["compose-hash"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    expected_sha = hashlib.sha256(deploy_cli.DEFAULT_COMPOSE_FILE.read_bytes()).hexdigest()
    assert out["sha256"] == expected_sha
    assert out["compose_hash"] == "0x" + expected_sha

    pinned_digest = "sha256:" + "ab" * 32
    rc = deploy_cli.main(["compose-hash", "--image-digest", pinned_digest])
    assert rc == 0
    out_pinned = json.loads(capsys.readouterr().out)
    assert out_pinned["pinned_image"] == f"{deploy_cli.DEFAULT_IMAGE}@{pinned_digest}"
    assert out_pinned["compose_hash"] != out["compose_hash"]
    # Deterministic across repeated calls:
    assert deploy_cli.compute_compose_hash(image_digest=pinned_digest) == out_pinned

    assert deploy_cli.main(["compose-hash", "--image-digest", "not-a-digest"]) == 1
    capsys.readouterr()

    # Unconfigured deployment.json status:
    empty_file = tmp_path / "deployment.json"
    empty_file.write_text(
        json.dumps({k: None for k in trust._DEPLOYMENT_FIELDS}, indent=2) + "\n"
    )
    assert deploy_cli.main(["status", "--deployment", str(empty_file)]) == 0
    status_before = json.loads(capsys.readouterr().out)
    assert status_before == {
        "active": False,
        "deployment_file": str(empty_file),
        "status": "unconfigured",
        "url": None,
    }

    # Invalid URL / hex / chain / missing offline root pubkey rejected without mutating file:
    root_hex = _compressed(KMS_ROOT).hex()
    for bad_args in (
        ["activate", "--url", "http://insecure.example", "--app-id", APP_ID.hex(), "--kms-contract", "0x" + "11" * 20, "--kms-root-public-key", root_hex, "--output", str(empty_file), "--offline"],
        ["activate", "--url", "https://vault.example/extra", "--app-id", APP_ID.hex(), "--kms-contract", "0x" + "11" * 20, "--kms-root-public-key", root_hex, "--output", str(empty_file), "--offline"],
        ["activate", "--url", "https://vault.example", "--app-id", "not-hex", "--kms-contract", "0x" + "11" * 20, "--kms-root-public-key", root_hex, "--output", str(empty_file), "--offline"],
        ["activate", "--url", "https://vault.example", "--app-id", APP_ID.hex(), "--kms-contract", "11" * 20, "--kms-root-public-key", root_hex, "--output", str(empty_file), "--offline"],
        ["activate", "--url", "https://vault.example", "--app-id", APP_ID.hex(), "--kms-contract", "0x" + "11" * 20, "--chain", "sepolia", "--kms-root-public-key", root_hex, "--output", str(empty_file), "--offline"],
        ["activate", "--url", "https://vault.example", "--app-id", APP_ID.hex(), "--kms-contract", "0x" + "11" * 20, "--output", str(empty_file), "--offline"],
    ):
        assert deploy_cli.main(bad_args) == 1
        capsys.readouterr()
    assert json.loads(empty_file.read_text())["url"] is None

    # Valid offline activation atomically writes deployment.json:
    assert (
        deploy_cli.main(
            [
                "activate",
                "--url",
                "https://app123-8080s.dstack.phala.network/",
                "--app-id",
                "0x" + APP_ID.hex().upper(),
                "--kms-contract",
                "0x" + ("11" * 20),
                "--chain",
                "base",
                "--kms-root-public-key",
                root_hex,
                "--output",
                str(empty_file),
                "--offline",
            ]
        )
        == 0
    )
    act = json.loads(capsys.readouterr().out)
    assert act["active"] is True and act["verified_live"] is False
    assert act["deployment"]["url"] == "https://app123-8080s.dstack.phala.network"
    assert act["deployment"]["app_id"] == APP_ID.hex()
    assert trust.load_deployment(empty_file) == act["deployment"]

    assert deploy_cli.main(["status", "--deployment", str(empty_file)]) == 0
    status_after = json.loads(capsys.readouterr().out)
    assert status_after["active"] is True
    assert status_after["status"] == "active"
    assert status_after["url"] == "https://app123-8080s.dstack.phala.network"


def test_deploy_vault_cli_verify_live_attestation_and_base_kms(tmp_path, monkeypatch, capsys):
    _base(monkeypatch, epoch=0)
    live_identity = _identity(
        compose_hash=COMPOSE_HASH,
        tls={"document": {"spki_sha256": "cd" * 32}},
    )
    monkeypatch.setattr(trust, "connect", lambda dep: (trust.verified_identity(dep, live_identity), "CERT"))

    out_file = tmp_path / "deployment.json"
    # Wrong expected compose hash aborts before writing deployment.json:
    assert (
        deploy_cli.main(
            [
                "activate",
                "--url",
                DEPLOYMENT["url"],
                "--app-id",
                "0x" + APP_ID.hex(),
                "--kms-contract",
                DEPLOYMENT["kms_contract"],
                "--chain",
                "base",
                "--expected-compose-hash",
                "0x" + "ff" * 32,
                "--output",
                str(out_file),
                "--verify-live",
            ]
        )
        == 1
    )
    capsys.readouterr()
    assert not out_file.exists()

    # Live verification auto-fetches kmsInfo() root key from Base and writes deployment.json:
    assert (
        deploy_cli.main(
            [
                "activate",
                "--url",
                DEPLOYMENT["url"],
                "--app-id",
                "0x" + APP_ID.hex(),
                "--kms-contract",
                DEPLOYMENT["kms_contract"],
                "--chain",
                "base",
                "--expected-compose-hash",
                "0x" + COMPOSE_HASH,
                "--output",
                str(out_file),
                "--verify-live",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["verified_live"] is True
    assert report["app_owner"] == "0x" + "99" * 20
    assert report["compose_hash"] == "0x" + COMPOSE_HASH
    assert report["deployment"] == DEPLOYMENT
    assert trust.load_deployment(out_file) == DEPLOYMENT


# ---------------------------------------------------------------------------
# 2. live_gtm_research Standing Pool Scope (1.50x OpenRouter + Deepline)
# ---------------------------------------------------------------------------


def test_sales_sandbox_constants_byte_identical_and_live_research_terms():
    # CRITICAL INVARIANT: sales_sandbox terms and hashes must not change by a single byte.
    assert pool_mod.POOL_SCOPE == "sales_sandbox"
    assert (
        pool_mod.POOL_TERMS_HASH
        == "sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1"
    )
    assert (
        pool_mod.POOL_TERMS_BY_RATE[12500][1]
        == "sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1"
    )
    assert (
        pool_mod.POOL_TERMS_BY_RATE[15000][1]
        == "sha256:29c76e6f5d945c6e68821a331423395a3445d37c2f9d8943dab79433e8b608bc"
    )
    assert (
        pool_mod.POOL_TERMS_BY_RATE[13000][1]
        == "sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d"
    )
    assert intake.PROVIDERS == ("openrouter",)

    assert pool_mod.LIVE_RESEARCH_POOL_SCOPE == "live_gtm_research"
    assert pool_mod.STANDING_POOL_SCOPES == ("sales_sandbox", "live_gtm_research")
    text, digest = pool_mod.standing_terms_for_scope("live_gtm_research", 15000)
    assert text == pool_mod.LIVE_RESEARCH_POOL_TERMS_150
    assert digest == pool_mod.LIVE_RESEARCH_POOL_TERMS_HASH
    assert "OpenRouter" in text and "Deepline" in text and "1.50 times" in text
    assert pool_mod.standing_terms_for_scope("sales_sandbox", 15000) == pool_mod.POOL_TERMS_BY_RATE[15000]

    doc = intake.terms("live", "live_gtm_research")
    assert doc == {
        "mode": "live",
        "task_scope": "live_gtm_research",
        "terms": pool_mod.LIVE_RESEARCH_POOL_TERMS_150,
        "terms_sha256": pool_mod.LIVE_RESEARCH_POOL_TERMS_HASH,
        "network": "finney",
        "netuid": 71,
        "cap_type": "lifetime",
        "reward_multiplier": "1.50",
        "providers": ["openrouter", "deepline"],
    }
    with pytest.raises(intake.IntakeError, match="collection_scope_unavailable"):
        intake.terms("pilot", "live_gtm_research")

    # Service terms routing when pool is active vs inactive:
    svc = object.__new__(ArenaService)
    svc._config = SimpleNamespace(mode="live", network_name="finney", netuid=71)
    state = {"active": True}
    svc._store = SimpleNamespace(
        _transport=SimpleNamespace(
            rpc=lambda name, params: state["active"]
            if name == "collection_pool_active_v1"
            else 15000
        )
    )
    svc.collection_mode = lambda: "live"
    assert svc.collection_terms("live_gtm_research") == doc
    assert svc.collection_terms(None)["task_scope"] == "sales_sandbox"
    state["active"] = False
    with pytest.raises(ServiceError, match="collection_inactive"):
        svc.collection_terms("live_gtm_research")


def test_live_gtm_research_cli_register_topup_phala_auto_seal_and_claim(monkeypatch, capsys):
    wallet_kp = Keypair.create_from_mnemonic(Keypair.generate_mnemonic())
    or_runtime = "sk-or-v1-" + "a" * 64
    or_mgmt = "sk-or-v1-" + "b" * 64
    dl_key = "dl_live_" + "c" * 40
    runtime_sha = hashlib.sha256(or_runtime.encode()).hexdigest()

    def upstream(method, host, target, headers, body, timeout, max_bytes):
        if host == "openrouter.ai" and target == "/api/v1/key":
            return UpstreamResponse(
                200,
                [("Content-Type", "application/json")],
                json.dumps(
                    {
                        "data": {
                            "disabled": False,
                            "is_management_key": False,
                            "limit_remaining": 250.0,
                            "usage": 10.0,
                        }
                    }
                ).encode(),
            )
        if host == "openrouter.ai" and target == f"/api/v1/keys/{runtime_sha}":
            return UpstreamResponse(
                200,
                [("Content-Type", "application/json")],
                json.dumps({"data": {"hash": runtime_sha, "disabled": False}}).encode(),
            )
        if host == "code.deepline.com" and target == "/api/v2/billing/balance":
            return UpstreamResponse(
                200,
                [("Content-Type", "application/json")],
                json.dumps({"balance_usd": 100.0}).encode(),
            )
        raise AssertionError(f"unexpected upstream call {host}{target}")

    enclave = Vault(
        encryption_key=ENCRYPTION,
        receipts_key=RECEIPTS,
        identity={"app_id": APP_ID.hex(), "compose_hash": COMPOSE_HASH},
        caller_token=TOKEN,
        tls_spki_sha256="ab" * 32,
        upstream=upstream,
        clock=lambda: 1_800_000_000,
    )
    enclave_identity = _identity(
        compose_hash=COMPOSE_HASH,
        tls={"document": {"spki_sha256": "ab" * 32}},
    )

    monkeypatch.setattr(trust, "load_deployment", lambda *a, **kw: DEPLOYMENT)
    monkeypatch.setattr(trust, "connect", lambda dep: (enclave_identity, "PEM"))
    monkeypatch.setattr(trust, "on_chain", lambda dep, ident, rpc: "0x" + "99" * 20)
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", TOKEN)
    collection_vault.client.cache_clear()
    monkeypatch.setattr(
        collection_vault,
        "client",
        lambda: SimpleNamespace(
            check=lambda **kwargs: enclave.check(kwargs),
        ),
    )

    recorded_registrations = []
    stored_keys = {}

    class FakeTransport:
        def rpc(self, name, params):
            if name == "collection_vault_protocol_v1":
                return "native-reservation-v1"
            if name == "collection_register_v1":
                recorded_registrations.append(params)
                stored_keys["openrouter"] = {
                    **params["p_openrouter"],
                    "provider": "openrouter",
                    "miner_hotkey": params["p_hotkey"],
                    "submission_id": "collection:" + params["p_id"],
                    "standing_consent":params["p_consent"],
                }
                if params["p_deepline"] is not None:
                    stored_keys["deepline"] = {
                        **params["p_deepline"],
                        "provider": "deepline",
                        "miner_hotkey": params["p_hotkey"],
                        "submission_id": "collection:" + params["p_id"],
                    "standing_consent":params["p_consent"],
                    }
                return {"status": "enrolled", "registration_id": params["p_id"]}
            if name == "collection_statement_v1":
                return {
                    "enrollments": [
                        {
                            "registration_id": r["p_id"],
                            "task_scope": r["p_consent"]["body"]["task_scope"],
                            "priority": r["p_consent"]["body"]["priority"],
                            "spend_limit_microusd": r["p_cap"],
                            "available_microusd": r["p_cap"],
                            "revoked_at": None,
                        }
                        for r in recorded_registrations
                    ],
                    "jobs": [],
                }
            if name == "collection_reward_statement_v1":
                return []
            if name == "collection_credential_v1":
                return stored_keys.get(params["p_provider"])
            if name == "collection_claim_v1":
                return {
                    "job_id": params["p_job"],
                    "batch_id": params["p_batch"],
                    "mode": params["p_mode"],
                    "scenario_id": params["p_scenarios"][0],
                    "model": params["p_models"][0],
                    "reward_rate_bps": 15000,
                    "deepline_key_id": stored_keys["deepline"]["key_id"],
                }
            raise AssertionError(f"unexpected RPC {name}")

    fake_db = FakeTransport()
    intake_svc = intake.CollectionIntake(fake_db, SimpleNamespace(), "live")

    class FakeSession:
        def get(self, url, timeout=30, allow_redirects=False):
            assert url.endswith("/arena/v1/collection/terms?task_scope=live_gtm_research")
            return SimpleNamespace(
                status_code=200,
                json=lambda: intake.terms("live", "live_gtm_research"),
            )

        def post(self, url, json=None, timeout=65, allow_redirects=False):
            if url.endswith("/statement"):
                res = intake_svc.statement(json["hotkey"])
                return SimpleNamespace(status_code=200, json=lambda: res)
            assert url.endswith("/register")
            # Plaintext keys must NEVER leave the miner CLI when Phala deployment.json is active!
            wire = contracts.canonical_json(json)
            assert or_runtime not in wire
            assert or_mgmt not in wire
            assert dl_key not in wire
            assert set(json["credentials"]) == {
                "provider",
                "envelope",
                "management_envelope",
                "deepline_envelope",
            }
            res = intake_svc.register(
                json["authorization"],
                "5" + "C" * 47,
                json["credentials"],
            )
            return SimpleNamespace(status_code=200, json=lambda: res)

    monkeypatch.setenv("OPENROUTER_API_KEY", or_runtime)
    monkeypatch.setenv("OPENROUTER_MANAGEMENT_KEY", or_mgmt)

    parser = miner_cli.build_parser()
    reg_args = parser.parse_args(
        [
            "collection-register",
            "--api-base-url",
            "https://arena.example",
            "--mode",
            "live",
            "--task-scope",
            "live_gtm_research",
            "--spend-limit-usd",
            "125",
            "--deepline-key",
            dl_key,
            "--accept-terms",
            pool_mod.LIVE_RESEARCH_POOL_TERMS_HASH,
        ]
    )
    assert collection_cli.run(reg_args, lambda _: wallet_kp, session=FakeSession()) == 0
    first_out = json.loads(capsys.readouterr().out)
    assert len(recorded_registrations) == 1
    first_reg = recorded_registrations[0]
    assert first_reg["p_consent"]["body"]["task_scope"] == "live_gtm_research"
    assert first_reg["p_cap"] == 125_000_000
    assert first_reg["p_openrouter"]["ciphertext_b64"].startswith("lov1.")
    assert first_reg["p_deepline"]["ciphertext_b64"].startswith("lov1.")

    # Verify collection-topup --task-scope live_gtm_research replaces the active research grant:
    topup_args = parser.parse_args(
        [
            "collection-topup",
            "--api-base-url",
            "https://arena.example",
            "--task-scope",
            "live_gtm_research",
            "--spend-limit-usd",
            "250",
            "--deepline-key",
            dl_key,
            "--accept-terms",
            pool_mod.LIVE_RESEARCH_POOL_TERMS_HASH,
        ]
    )
    assert collection_cli.run(topup_args, lambda _: wallet_kp, session=FakeSession()) == 0
    topup_out = json.loads(capsys.readouterr().out)
    assert topup_out["revoked_registration_ids"] == [first_out["registration_id"]]
    assert recorded_registrations[-1]["p_consent"]["body"]["replaces_registration_id"] == first_out["registration_id"]
    assert recorded_registrations[-1]["p_cap"] == 250_000_000

    # Verify claim_research_pool and claim_pool dispatch research-* scenarios and lov1. credentials:
    research_exp = SimpleNamespace(
        batch_id="pool-" + "e" * 64,
        settings_hash="sha256:" + "1" * 64,
        raw={
            "id": "live-gtm-pack-1",
            "mode": "live",
            "task_scope": "live_gtm_research",
            "terms_sha256": pool_mod.LIVE_RESEARCH_POOL_TERMS_HASH,
            "payment_rule": pool_mod.POOL_PAYMENT_RULE,
        },
        slots=[
            (
                {"scenario_id": "research-b2b-saas-icp-01"},
                {"model": v3.FAR, "budget_microusd": 80_000},
                0,
            )
        ],
    )
    leased = intake_svc.claim_pool(research_exp, "a" * 40)
    assert leased["scenario_id"] == "research-b2b-saas-icp-01"
    assert leased["reward_rate_bps"] == 15000
    assert leased["deepline_key_id"] == stored_keys["deepline"]["key_id"]
    assert intake_svc.credential(leased["job_id"], leased["lease_token"], "openrouter").startswith("lov1.")
    assert intake_svc.credential(leased["job_id"], leased["lease_token"], "deepline").startswith("lov1.")

    # Non-research scenario IDs are rejected on live_gtm_research packs:
    bad_exp = deepcopy(research_exp)
    bad_exp.slots = [({"scenario_id": "P9-s10000001"}, {"model": v3.FAR, "budget_microusd": 80_000}, 0)]
    with pytest.raises(intake.IntakeError, match="collection_scenarios_invalid"):
        intake_svc.claim_research_pool(bad_exp, "a" * 40)


# ---------------------------------------------------------------------------
# 3. V4 Multi-Stage Chain Sandboxes (P12-P15) & Multi-Round bf16 Checkpoints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["P12", "P13", "P14", "P15"])
def test_v4_chain_grader_admitted_for_p12_through_p15(family, tmp_path):
    key = Ed25519PrivateKey.generate()
    pk = tmp_path / f"{family}.pem"
    pk.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    pk.chmod(0o600)

    entry = deepcopy(v3.sandbox("P9"))
    entry["family"] = family
    entry["grader"] = "chain"
    item = {"artifact_sha256": "sha256:" + "d" * 64}
    entry["evidence"] = {
        "independent_solver": dict(item, tested=240, matched=240),
        "teacher": dict(item, tested=60, passed=56, misses_reviewed=4),
        "lazy_policies": dict(
            item, failures=["suppress_all", "release_all", "copy_first", "cite_nothing"]
        ),
        "patterns": dict(item, distinct=entry["patterns"]),
        "student": dict(
            item,
            model=v3.INKLING_STUDENT,
            model_revision=v3.INKLING_STUDENT_REVISION,
            tested=60,
            passed=24,
        ),
        "partition": dict(item, split_sha256=entry["partition"]),
    }
    assert v3.validate_catalog_entry(entry) == entry
    assert v3.verify_admission(sign(entry, pk), key.public_key()) == entry

    bad_grader = deepcopy(entry)
    bad_grader["grader"] = "unreviewed_grader"
    with pytest.raises(ValueError, match="invalid sandbox catalog record"):
        v3.validate_catalog_entry(bad_grader)


def test_multi_round_bf16_student_checkpoint_signing_and_freeze_while_quarantining_fp4(
    tmp_path, monkeypatch
):
    round1_rev = "1a2b3c4d" * 5
    assert not v3.is_approved_student(v3.INKLING_STUDENT, round1_rev)
    assert not v3.is_approved_student_checkpoint(v3.INKLING_STUDENT, round1_rev)
    assert v3.is_approved_student_checkpoint(
        "ThinkingMachines/Inkling-2-Mini", round1_rev, extra_revisions=[round1_rev]
    )
    assert not v3.is_approved_student_checkpoint(
        "unapproved/student", round1_rev, extra_revisions=[round1_rev]
    )
    with pytest.raises(ValueError, match="40-char lowercase hex SHA"):
        v3.is_approved_student_checkpoint(
            v3.INKLING_STUDENT, round1_rev, extra_revisions=["primeintellect/fp4"]
        )

    harness, builders, system_text, prompt_text = _mock_native_sources(monkeypatch)
    run_folder = tmp_path / "round1-fail-dossier"
    dossier = _make_dossier(
        run_folder,
        model=v3.INKLING_STUDENT,
        disposition="release",
        prompt_text=prompt_text,
        system_text=system_text,
    )

    # Without --student-revision / extra_student_revisions, Round 1 checkpoint is rejected!
    with pytest.raises(ValueError, match="unexpected student weights"):
        node_trajectory(
            dossier,
            harness=harness,
            builders=builders,
            producer_run_id="r1-fail-0",
            student_model=v3.INKLING_STUDENT,
            model_revision=round1_rev,
            repeat=0,
        )
    with pytest.raises(ValueError, match="invalid local student weights"):
        prepare_student_source(
            harness,
            builders,
            run_folder,
            model=v3.INKLING_STUDENT,
            model_revision=round1_rev,
        )

    # The producer binds the model's verified checkpoint revision to the original dossier.
    import hashlib
    import json
    summary = dict(schema="poet.student-trajectory.v1", producer_run_id=run_folder.name,
                   student_model=v3.INKLING_STUDENT, model_revision=round1_rev,
                   scenario_id="P9-s10000000", repeat=0,
                   original_sha256={k: hashlib.sha256(v.encode()).hexdigest() for k, v in dossier.items()})
    (run_folder / "student.json").write_text(json.dumps(summary))
    settings = dict(mode="C3", model=v3.INKLING_STUDENT, revision=round1_rev,
                    checkpoint_revision=round1_rev, family="P9", seeds=[10000000])
    (run_folder.parent / "settings.json").write_text(json.dumps(settings))
    (run_folder / "student.json").chmod(0o600)
    (run_folder.parent / "settings.json").chmod(0o600)
    assert not v3.is_approved_student_checkpoint(v3.INKLING_STUDENT, v3.QWEN_STUDENT_REVISION,
                                                 extra_revisions=[v3.QWEN_STUDENT_REVISION])
    with pytest.raises(ValueError, match="original node evidence"):
        prepare_student_source(harness, builders, run_folder, model=v3.INKLING_STUDENT,
                               model_revision="b" * 40, extra_student_revisions=["b" * 40])
    # With extra_student_revisions=(round1_rev,), node rollout + C4 student source + provenance succeed!
    traj = node_trajectory(
        dossier,
        harness=harness,
        builders=builders,
        producer_run_id="r1-fail-0",
        student_model=v3.INKLING_STUDENT,
        model_revision=round1_rev,
        repeat=0,
        extra_student_revisions=(round1_rev,),
    )
    assert traj["model"] == v3.INKLING_STUDENT
    assert traj["model_revision"] == round1_rev

    src = prepare_student_source(
        harness,
        builders,
        run_folder,
        model=v3.INKLING_STUDENT,
        model_revision=round1_rev,
        extra_student_revisions=(round1_rev,),
    )
    assert (
        validate_student_source(
            harness, builders, src, extra_student_revisions=(round1_rev,)
        )["student_model_revision"]
        == round1_rev
    )

    key = Ed25519PrivateKey.generate()
    pk = tmp_path / "trainer.pem"
    pk.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    pk.chmod(0o600)
    pub = tmp_path / "trainer.pub"
    pub.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    )
    monkeypatch.setenv("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE", str(pub))

    entry = v3.sandbox("P9")
    src_hash = xp._hash(src)
    receipt = sign(
        {
            "schema": "collection.poet-student-sources.v2",
            "student_revisions": [round1_rev],
            "producer": "poet-round1",
            "split_sha256": entry["partition"],
            "sources": {
                src_hash: {
                    "role": "checkpoint_student",
                    "model": v3.INKLING_STUDENT,
                    "model_revision": round1_rev,
                    "source_run_id": "r1-fail-0",
                    "split": "training",
                    "rights": "owned_synthetic_training_and_review",
                }
            },
        },
        pk,
    )
    raw = schedule._pack(
        v3.program("C4", "P9", "base", source_kind="node_student"),
        [v3.source_case(src)],
        (v3.CLOSE, v3.FAR),
        dict.fromkeys((v3.CLOSE, v3.FAR), 25_000),
        receipts=receipt,
    )
    spec = xp.load_experiment(raw, PROMPT)
    assert xp.verify_provenance(spec, receipt, {src_hash: src})["student_revisions"] == [round1_rev]

    # Freeze Round 2 arms from Round 1 bf16 node runs + 8 hosted fp4 C3 runs (which MUST stay quarantined out of A1/A2/A3/A10/A12/A13/A14!).
    teachers = [
        freeze_row("close-pass", freeze.CLOSE, 1, True),
        freeze_row("far-pass", freeze.FAR, 1, True),
    ]
    c4_row = freeze_row("r1-c4-rescue", freeze.FAR, 1, True)
    c4_row["experiment"]["role"] = "continuation"
    c4_row["experiment"]["program"].update(collection="C4", source_kind="node_student")

    hosted_fp4_rows = []
    for rep in range(8):
        fp4_r = freeze_row(f"subnet-fp4-c3-{rep}", v3.INKLING_STUDENT, rep + 1, rep < 4, student=True)
        fp4_r["model"] = v3.INKLING_STUDENT
        fp4_r["model_revision"] = "thinkingmachines/inkling-2-mini-20261120"
        fp4_r["provider_route"] = "primeintellect/fp4"
        fp4_r["repeat_group_id"] = "sha256:" + "7" * 64
        if rep >= 4:
            fp4_r["messages"][2]["content"] = f'{{"plan":"fp4-wrong-{rep}"}}'
        hosted_fp4_rows.append(fp4_r)

    def export_stream(*_):
        for t in teachers:
            yield t, None, "pack-teachers"
        pair = {
            "run_id": c4_row["run_id"],
            "scenario_id": c4_row["scenario_id"],
            "split": c4_row["split"],
            "context": c4_row["messages"][:2],
            "chosen": c4_row["messages"][2],
            "rejected": {
                "role": "assistant",
                "content": "Premature ungrounded answer.",
            },
            "step_checks": {"same_pre_state": True},
            "student_model": v3.INKLING_STUDENT,
        }
        yield c4_row, pair, "pack-c4"
        for fp4_r in hosted_fp4_rows:
            yield fp4_r, None, "pack-fp4"

    monkeypatch.setattr(freeze, "packs", export_stream)

    r1_nodes = []
    for rep in range(8):
        passed = rep < 4
        r = _student_row(f"r1-bf16-{rep}", v3.INKLING_STUDENT, round1_rev, rep, passed)
        r["repeat_group_id"] = "sha256:" + "8" * 64
        if not passed:
            r["messages"][2]["content"] = f"Wrong answer {rep}"
        r1_nodes.append(r)

    # Omitting student_revisions rejects Round 1 bf16 node weights:
    with pytest.raises(ValueError, match="approved untuned weights"):
        freeze.freeze(
            tmp_path,
            tmp_path / "rejected-freeze",
            snapshot="9" * 64,
            node_rows=[(r, "node-r1") for r in r1_nodes],
        )

    # Supplying student_revisions=(round1_rev,) freezes A1/A2/A3/A4/A8/A10/A14 from bf16 while excluding fp4 from positive SFT/RLOO!
    base_nodes = []
    for rep in range(8):
        passed = rep < 4
        base = _student_row(f"base-bf16-{rep}", v3.INKLING_STUDENT, v3.INKLING_STUDENT_REVISION, rep, passed)
        base["repeat_group_id"] = "base-group"
        base_nodes.append(base)
    out_bundle = tmp_path / "round2-bundle"
    manifest = freeze.freeze(
        tmp_path,
        out_bundle,
        snapshot="9" * 64,
        node_rows=[(r, "node-r1") for r in r1_nodes + base_nodes],
        student_model=v3.INKLING_STUDENT,
        student_revisions=[round1_rev],
    )
    assert manifest["student_model"] == v3.INKLING_STUDENT
    assert manifest["student_revisions"] == [round1_rev]
    for arm in ("A1", "A2", "A3", "A10", "A14"):
        text = (out_bundle / "arms" / f"{arm}.jsonl").read_text()
        assert manifest["arm_counts"][arm]["examples"] > 0
        assert "r1-bf16-" in text
        assert "subnet-fp4-c3-" not in text and "base-bf16-" not in text
    group_file = tmp_path / "round2-groups.jsonl"
    assert freeze.materialize(out_bundle, "A14", group_file) == 1
    group = json.loads(group_file.read_text())
    assert group["model_revision"] == round1_rev and group["scenario_id"]
    assert len(group["members"]) == 8
    for arm in ("A4", "A8"):
        assert manifest["arm_counts"][arm]["examples"] > 0
