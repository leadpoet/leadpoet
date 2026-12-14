"""Full rounds through the service on disposable PostgreSQL (labarena.md 18.2, 18.6, 18.7, 18.8).

Fake runners execute an admitted source bundle through the real worker socket
bridge, the real broker (fake provider transport), the real ledger, and the
real scoring plan with a deterministic fake judge; the round then publishes
and the public verifier rebuilds it from the published bundle.
"""

from __future__ import annotations

import base64
import hashlib
import gzip
import io
import json
import socketserver
import subprocess
import tarfile
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from bittensor_wallet import Keypair

from lab_arena import chain as chain_module
from lab_arena import broker as br, code_review, contracts, driver as arena_driver, runner as rn, runtime, scoring, service as svc, shim, signing, source_bundle, submission_runtime, verify
from lab_arena.code_review_runtime import SubmissionCodeReviewer
from tests.lab_arena.judge_default_activation_test import LEGACY_MODELS

SCORER_IMAGE_DIGEST = "sha256:" + "5" * 64  # the Arena-built judge image validators run
SCORER_IMAGE_REFERENCE = "arena.example/lab-arena/judge@" + SCORER_IMAGE_DIGEST
from lab_arena.store import (
    ArenaStore,
    PsycopgTransport,
    hash_lease_token,
    new_lease_token,
)
from lab_arena.promotion import GitPromoter
from tests.lab_arena.icp_fixtures import daily_icps
from tests.lab_arena.test_lab_arena_runner import FakeExportImageCache
from tests.lab_arena.lab_arena_pg_harness import (
    CURRENT_PROVIDER_SERVICE_MIGRATIONS,
    database_with_lab_arena_migration,
    prepare_current_service_reads,
    current_service_database,
)

KEYS: Dict[str, Keypair] = {}
# Miners' own provider keys, injected by the fake broker: none may ever reach a row, object, event, or bundle.
CANARY_DEEPLINE_KEY = "dl_canary_" + "x" * 30
CANARY_DOG_KEY = "dogcanary" + "y" * 30
CANARY_OPENROUTER_KEY = "sk-or-v1-" + "o" * 40
CANARY_OPENROUTER_MANAGEMENT_KEY = "sk-or-v1-" + "m" * 40
CANARY_KEYS = {"deepline": CANARY_DEEPLINE_KEY, "scrapingdog": CANARY_DOG_KEY, "openrouter": CANARY_OPENROUTER_KEY}


def assert_canary_absent(harness, connect) -> None:
    """Section 18.5: the provider keys never reach rows, objects, events, or bundles."""

    for path in harness.objects_root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert all(canary.encode() not in data for canary in CANARY_KEYS.values()), path
    connection = connect()
    connection.autocommit = True
    try:
        with connection.cursor() as cursor:
            for table in ("lab_arena_rounds", "lab_arena_submissions", "lab_arena_runs", "lab_arena_ledger", "lab_arena_submission_credentials"):
                for canary in (*CANARY_KEYS.values(), CANARY_OPENROUTER_MANAGEMENT_KEY):
                    cursor.execute("SELECT count(*) FROM public.%s WHERE row_to_json(%s)::text LIKE %%s" % (table, table), ("%" + canary + "%",))
                    assert cursor.fetchone()[0] == 0, (table, canary)
    finally:
        connection.close()


def keypair(label: str) -> Keypair:
    if label not in KEYS:
        KEYS[label] = Keypair.create_from_uri("//" + label)
    return KEYS[label]


def wallet_verify(hotkey: str, signature: str, message: str) -> bool:
    try:
        raw = bytes.fromhex(signature[2:] if signature.startswith("0x") else signature)
        return bool(Keypair(ss58_address=hotkey).verify(message.encode("utf-8"), raw))
    except Exception:
        return False


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance_to(self, iso: str) -> None:
        self.now = datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) + timedelta(seconds=1)


class FakeHead:
    def __init__(self, number: int) -> None:
        self.number = number
        self.hash = "0x" + hashlib.sha256(b"block-%d" % number).hexdigest()


class FakeChain:
    def __init__(self, runners: List[str], *, epoch: int = 24800) -> None:
        self.runners = list(runners)
        self.epoch = epoch
        self.block = 8_700_000
        self.owned: Dict[str, List[str]] = {}
        self.registered: List[str] = []
        self.netuid = 71
        self.stakes: Dict[str, float] = {}
        self.permits: Dict[str, bool] = {}
        self.active: Dict[str, bool] = {}

    def finalized_head(self):
        return FakeHead(self.block)

    def metagraph(self, finalized=True):
        assert finalized is True
        hotkeys = list(dict.fromkeys(self.runners + self.registered + [
            hotkey for owned in self.owned.values() for hotkey in owned
        ]))
        owners = {hotkey: keypair("owner-" + hotkey).ss58_address for hotkey in hotkeys}
        for runner, owned in self.owned.items():
            for hotkey in owned:
                owners[hotkey] = owners[runner]
        return chain_module.MetagraphSnapshot(
            netuid=self.netuid, block_number=self.block, block_hash=self.finalized_head().hash,
            hotkeys=tuple(hotkeys), coldkeys=tuple(owners[hotkey] for hotkey in hotkeys),
            validator_permit=tuple(self.permits.get(hotkey, hotkey in self.runners) for hotkey in hotkeys),
            stake=tuple(self.stakes.get(hotkey, 100_000.0) for hotkey in hotkeys),
            active=tuple(self.active.get(hotkey, True) for hotkey in hotkeys),
        )

    def current_settlement_epoch(self) -> int:
        return self.epoch

    def hotkeys_owned_by_same_coldkey(self, hotkey: str) -> List[str]:
        return list(self.owned.get(hotkey, []))

    def uid_for_hotkey(self, hotkey: str):
        return 1

    def validator_permit_hotkeys(self) -> List[str]:
        return list(self.runners)


class FakeProviderTransport:
    def __init__(self):
        self.review_requests = []
        self._deepline_lock = threading.Lock()
        self._deepline_jobs = []
        self._deepline_executions = {}

    def send(
        self,
        *,
        method,
        url,
        headers,
        body,
        timeout_seconds,
        max_response_bytes=None,
    ):
        if "-refused" in url or any("-refused" in str(value) for value in headers.values()):
            # The provider rejects a revoked miner key.
            return br.ProviderResponse(401, {"content-type": "application/json"}, b'{"error": "invalid key"}')
        if method == "GET" and url.startswith(br.DEEPLINE_EXACT_BILLING_URL):
            assert headers["authorization"] == "Bearer " + CANARY_DEEPLINE_KEY
            request_id = parse_qs(urlsplit(url).query)["request_id"][0]
            with self._deepline_lock:
                entries = [row for row in self._deepline_jobs if row["request_id"] == request_id]
            return br.ProviderResponse(200, {"content-type": "application/json"}, json.dumps({
                "recent": {"request_id": request_id, "entries": entries},
            }).encode())
        if method == "GET" and url.startswith(br.DEEPLINE_EXECUTION_BY_KEY_URL):
            assert headers["authorization"] == "Bearer " + CANARY_DEEPLINE_KEY
            execution_key = unquote(url[len(br.DEEPLINE_EXECUTION_BY_KEY_URL):])
            with self._deepline_lock:
                execution = self._deepline_executions.get(execution_key)
            return br.ProviderResponse(200 if execution else 404, {
                "content-type": "application/json", "x-deepline-idempotency-supported": "true",
            }, json.dumps(execution or {}).encode())
        if method == "GET" and url.startswith(br.DEEPLINE_BILLING_HISTORY_URL):
            assert headers["authorization"] == "Bearer " + CANARY_DEEPLINE_KEY
            with self._deepline_lock:
                entries = list(reversed(self._deepline_jobs[-50:]))
            payload = json.dumps(
                {
                    "recent": {
                        "entries": entries,
                        "has_more": False,
                        "next_cursor": None,
                    }
                }
            ).encode()
            return br.ProviderResponse(
                200, {"content-type": "application/json"}, payload
            )
        request = json.loads(body.decode("utf-8"))
        if request.get("model") == code_review.DEFAULT_REVIEW_MODEL:
            assert headers["Authorization"] == "Bearer " + CANARY_OPENROUTER_KEY
            submitted = json.loads(request["messages"][1]["content"])
            reviewed_files = [
                item["path"] for item in submitted["submission_files"]
            ]
            self.review_requests.append(request)
            payload = json.dumps({
                "model": code_review.DEFAULT_REVIEW_MODEL,
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({
                            "verdict": "pass",
                            "summary": "Every supplied source file was reviewed.",
                            "reviewed_files": reviewed_files,
                            "findings": [],
                        }),
                    },
                }],
                "usage": {"cost": "0"},
            }).encode()
            return br.ProviderResponse(
                200, {"content-type": "application/json"}, payload
            )
        assert method == "POST"
        assert headers["authorization"] == "Bearer " + CANARY_DEEPLINE_KEY
        operation = request["operation"]
        with self._deepline_lock:
            job_id = "fake-deepline-job-%d" % (len(self._deepline_jobs) + 1)
            self._deepline_jobs.append(
                {
                    "id": "usage-" + job_id,
                    "request_id": job_id,
                    "operation": operation,
                    "provider": request["provider"],
                    "credits": 0,
                    "delta": 0,
                    "charge_state": "posted",
                    "charge_finality": "final",
                    "billing_mode": "deduct_on_settle",
                    "metadata": {},
                }
            )
            execution_key = headers.get("idempotency-key")
            if execution_key is not None:
                self._deepline_executions[execution_key] = {
                    "requestId": job_id, "toolId": operation,
                    "executionRecovery": {"idempotencyKey": execution_key, "state": "completed"},
                }
        payload = json.dumps(
            {
                "job_id": job_id,
                "results": [{"url": "https://co1.example.com", "title": "Co"}],
                "status": "completed",
            }
        ).encode()
        return br.ProviderResponse(200, {"content-type": "application/json"}, payload)


class FakeCredentialManager:
    def validate_and_encrypt(self, credentials, *, submission_id, miner_hotkey):
        assert credentials == {
            "openrouter_api_key": CANARY_OPENROUTER_KEY,
            "openrouter_management_key": CANARY_OPENROUTER_MANAGEMENT_KEY,
            "deepline_api_key": CANARY_DEEPLINE_KEY,
        }
        assert submission_id and miner_hotkey
        return {
            provider: base64.b64encode(("kms-ciphertext-" + provider).encode()).decode()
            for provider in ("openrouter", "deepline")
        }

    def runtime_key(self, row, provider):
        assert row["provider"] == provider
        return CANARY_KEYS[provider]


PRICED_MODELS = (
    "openai/gpt-4o-mini",
    code_review.DEFAULT_REVIEW_MODEL,
    *sorted(set(scoring.DEFAULT_JUDGE_MODELS.values())),
    *sorted(set(LEGACY_MODELS.values())),
)


def price_table(models=PRICED_MODELS):
    rows = {model: {"prompt": "0.00000015", "completion": "0.0000006", "request": "0", "image": "0", "web_search": "0", "internal_reasoning": "0"} for model in models}
    # Native Sonar search is charged without an explicit web-search tool.
    # Keep this controlled catalog admissible for the real broker boundary.
    for model in ("perplexity/sonar", "perplexity/sonar-pro"):
        if model in rows:
            rows[model]["web_search"] = "0.005"
    return br.validate_price_table({"schema_version": br.PRICE_TABLE_SCHEMA_VERSION, "fetched_at": "2026-09-02T00:00:00Z", "source": br.OPENROUTER_MODELS_URL, "models": rows})


def deterministic_scorer(companies, icp, is_reference_model):
    from qualification.scoring.competition import apply_company_judgment_context

    assert is_reference_model is False
    scored, _ = verify.bucket_skip(icp, companies)
    rows = []
    for index in scored:
        name = str(companies[index]["company_name"])
        score = 30.0 + int(hashlib.sha256(name.encode()).hexdigest(), 16) % 60
        from tests.test_arena_company_quality_policy import _positive_breakdown
        domain = urlsplit(companies[index]["company_website"]).hostname
        row = _positive_breakdown(name, domain, name.lower().replace(" ", "-"))
        row.update(final_score=float(score), intent_signal_raw=float(score),
                   intent_signal_final=float(score), proof_quote="private")
        row["intent_signals_detail"][0].update(raw=float(score), after_decay=float(score))
        rows.append(row)
    return apply_company_judgment_context(companies, rows, company_quality=False)


def test_deterministic_scorer_accepts_empty_output_and_preserves_measured_evidence():
    icp = daily_icps()[0]
    assert deterministic_scorer([], icp, False) == []
    company = {
        "company_name": "Scorer Control",
        "company_website": "https://scorer-control.example.com",
        "company_linkedin": "", "employee_count": icp["employee_count"][0],
        "industry": icp["industry"], "company_stage": icp["company_stage"],
        "country": "United States", "state": "",
        "fit_summary": "The company matches the ICP.",
        "fit_evidence_urls": ["https://scorer-control.example.com/about"],
        "intent_signals": [{
            "description": "Raised a round",
            "url": "https://scorer-control.example.com/funding",
            "date": "2026-08-01", "why_now": "Funding makes outreach timely.",
            "snippet": "Funding announced", "matched_icp_signal": 0,
        }],
    }
    rows = deterministic_scorer([company], icp, False)
    expected = float(30 + int(hashlib.sha256(b"Scorer Control").hexdigest(), 16) % 60)
    assert len(rows) == 1 and rows[0]["company_index"] == 0
    assert rows[0]["final_score"] == expected
    assert rows[0]["intent_signal_final"] == expected
    assert rows[0]["intent_signals_detail"][0]["after_decay"] == expected


class ModelSandbox:
    """A fake model: reads the ICP, calls Deepline's Exa search through the shim bridge, writes companies."""

    def __init__(self, *, flavor_by_submission: Dict[str, str], broken_submissions: set, scorer=None):
        self.flavor_by_submission = flavor_by_submission
        self.broken_submissions = broken_submissions  # shared with the harness, mutated by tests
        self.scorer = scorer
        self.lock = threading.Lock()
        self.runs = 0
        self.inflate_scores = False  # a cheating validator reports 99.0 for every company
        self.judge_failures: set[tuple[str, int]] = set()
        self.empty_outputs: set[tuple[str, int]] = set()

    def _score_companies(self, companies, icp):
        scorer = deterministic_scorer if self.scorer is None else self.scorer
        return scorer(companies, icp, False)

    def run_icp(self, spec: runtime.SandboxSpec, **_):
        with self.lock:
            self.runs += 1
        runtime_digest = "sha256:" + spec.rootfs_path.parent.name.split("sha256-")[1]
        input_document = json.loads((spec.input_dir / runtime.INPUT_FILE_NAME).read_text())
        icp = input_document["icp"]
        import os

        scoring_run = input_document.get("schema_version") == scoring.SCORING_INPUT_SCHEMA_VERSION
        # Production sandboxes are separate processes. This in-process fake
        # shares os.environ across worker threads, so serialize only the fake
        # environment switch to prevent one run from using another run's socket.
        with self.lock:
            os.environ[shim.WORKER_SOCKET_ENV] = str(spec.socket_path)
            try:
                status, _headers, body = shim.dispatch("deepline.execute", {"tool": "exa_search", "payload": {"query": icp["prompt"][:200]}}, 5000)
                if not scoring_run and status != 200:
                    # A caller-caused provider error makes this model run fail.
                    return runtime.fake_result(exit_code=1, output_bytes=None, stderr=b"provider error %d" % status)
                if scoring_run and status != 200:
                    failure = scoring.build_scoring_failure(
                        input_document["scored_run_id"],
                        "judge_error",
                        detail="provider error %d" % status,
                    )
                    return runtime.fake_result(
                        exit_code=0, output_bytes=json.dumps(failure).encode()
                    )
                assert status == 200
            finally:
                os.environ.pop(shim.WORKER_SOCKET_ENV, None)
        if scoring_run:
            # A scoring assignment: the validator's judge sandbox (the pinned scorer image, trusted mode).
            assert runtime_digest == SCORER_IMAGE_DIGEST and spec.extra_environment.get(shim.TRUSTED_SCORER_ENV) == "1" and spec.entry_command == runtime.SCORER_ENTRY_COMMAND
            companies = list(input_document["companies"])
            flavor = (
                str(companies[0].get("company_name") or "").split(" Company ", 1)[0]
                if companies
                else ""
            )
            position = int(str(icp["icp_id"]).rsplit("_", 1)[-1]) - 1
            if (flavor, position) in self.judge_failures:
                return runtime.fake_result(
                    exit_code=1, output_bytes=None, stderr=b"judge failure"
                )
            breakdowns = self._score_companies(companies, icp)
            if self.inflate_scores:
                breakdowns = [dict(row, final_score=99.0) for row in breakdowns]
            output = scoring.build_scoring_output(input_document["scored_run_id"], breakdowns)
            return runtime.fake_result(exit_code=0, output_bytes=json.dumps(output).encode())
        assert spec.entry_command == runtime.AGENT_ENTRY_COMMAND
        assert runtime_digest == SCORER_IMAGE_DIGEST
        assert spec.source_dir is not None
        submission_id = spec.source_dir.parent.name.removeprefix("submission-")
        if submission_id in self.broken_submissions:
            return runtime.fake_result(exit_code=1, output_bytes=None, stderr=b"crash")
        flavor = self.flavor_by_submission.get(submission_id)
        if flavor is None:
            flavor = (spec.source_dir / "flavor.txt").read_text(encoding="utf-8")
            self.flavor_by_submission[submission_id] = flavor
        position = int(str(icp["icp_id"]).rsplit("_", 1)[-1]) - 1
        bucket = icp["employee_count"][0]
        companies = [] if (flavor, position) in self.empty_outputs else [
            {
                "company_name": "%s Company %d" % (flavor, i),
                "company_website": "https://%s-%d.example.com" % (flavor.lower(), i),
                "company_linkedin": "",
                "industry": icp["industry"],
                "employee_count": bucket,
                "company_stage": str(icp.get("company_stage") or ""),
                "country": icp.get("country") or "United States",
                "state": "",
                "fit_summary": "The company matches the ICP.",
                "fit_evidence_urls": [
                    "https://%s-%d.example.com/about" % (flavor.lower(), i)
                ],
                "intent_signals": [
                    {
                        "description": "Raised a round",
                        "url": "https://news.example.com/%s/%d" % (flavor, i),
                        "date": "2026-08-01",
                        "why_now": "The funding makes outreach timely.",
                        "snippet": "Funding announced",
                        "matched_icp_signal": 0,
                    }
                ],
            }
            for i in range(5)
        ]
        spec.output_path.write_bytes(json.dumps({"companies": companies}).encode())
        return runtime.fake_result(exit_code=0, output_bytes=runtime.read_output(spec), stdout=b"done\n")


class InProcessApi:
    def __init__(self, service: svc.ArenaService) -> None:
        self.service = service

    errors: List[str] = []

    def _guard(self, call):
        try:
            return call()
        except svc.ServiceError as exc:
            return {"status": "rejected", "code": exc.code}
        except Exception as exc:
            InProcessApi.errors.append("%s: %s" % (type(exc).__name__, str(exc)[:1500]))
            raise

    def current(self):
        return self.service.public_current()

    def round(self, round_id):
        return self.service.public_round(round_id)

    def claim(self, envelope):
        return self._guard(lambda: self.service.handle_claim(envelope))

    def provider(self, run_id, lease_token, frame):
        try:
            return self.service.handle_provider(run_id, lease_token, frame)
        except Exception as exc:
            InProcessApi.errors.append("%s: %s" % (type(exc).__name__, str(exc)[:1500]))
            raise

    def complete(self, envelope):
        return self._guard(lambda: self.service.handle_complete(envelope))

    def source(self, run_id, lease_token):
        try:
            return self.service.handle_source(run_id, lease_token)
        except Exception as exc:
            InProcessApi.errors.append(
                "%s: %s" % (type(exc).__name__, str(exc)[:1500])
            )
            raise


def flavor_source_archive(
    flavor: str,
    *,
    include_license: bool = True,
    license_contents: bytes | None = None,
) -> bytes:
    """Build one small source archive whose bytes identify the fake behavior."""

    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            members = [
                ("harness.py", b"def run_icp(icp):\n    return []\n"),
                ("flavor.txt", flavor.encode("utf-8")),
            ]
            if include_license:
                members.append(
                    (
                        "LICENSE",
                        license_contents
                        if license_contents is not None
                        else Path(__file__)
                        .resolve()
                        .parents[2]
                        .joinpath("LICENSE")
                        .read_bytes(),
                    )
                )
            for name, data in members:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    payload = raw.getvalue()
    source_bundle.validate_source_archive(payload)
    return payload


def promotion_repository(root: Path) -> Path:
    """Create local main/lab heads for the real baseline promoter."""

    remote = root / "remote.git"
    seed = root / "seed"

    def git(cwd: Path, *arguments: str) -> str:
        return subprocess.run(
            ("git", *arguments), cwd=cwd, check=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ).stdout.decode().strip()

    git(root, "init", "--bare", str(remote))
    git(root, "init", str(seed))
    git(seed, "config", "user.name", "Test")
    git(seed, "config", "user.email", "test@example.test")
    (seed / "old.txt").write_text("main", encoding="utf-8")
    git(seed, "add", ".")
    git(seed, "commit", "-m", "main")
    main = git(seed, "rev-parse", "HEAD")
    git(seed, "switch", "-c", "lab")
    (seed / "old.txt").write_text("lab", encoding="utf-8")
    git(seed, "commit", "-am", "lab")
    lab = git(seed, "rev-parse", "HEAD")
    git(seed, "remote", "add", "origin", str(remote))
    git(seed, "push", "origin", "%s:refs/heads/main" % main, "%s:refs/heads/lab" % lab)
    return remote


class FixtureObjectStore(svc.LocalObjectStore):
    def presign_put(self, ref, *, size_bytes, content_type, expires_seconds):
        return {
            "upload_url": "https://uploads.example/" + ref,
            "upload_headers": {
                "content-type": content_type,
                "content-length": str(size_bytes),
                "if-none-match": "*",
            },
            "expires_in_seconds": expires_seconds,
        }


@pytest.fixture(autouse=True)
def local_worker_socket_polling(monkeypatch):
    """Avoid a half-second shutdown wait per in-process fixture assignment."""
    serve_forever = socketserver.ThreadingUnixStreamServer.serve_forever

    def serve_local(server, poll_interval=0.01):
        return serve_forever(server, poll_interval=poll_interval)

    monkeypatch.setattr(socketserver.ThreadingUnixStreamServer, "serve_forever", serve_local)


def test_round_worker_poll_interval(monkeypatch):
    # Observe the timeout sent to the selector without a wall-clock assertion.
    import selectors
    import tempfile

    class PollObserved(Exception):
        pass

    def observe(selector, timeout=None):
        raise PollObserved(timeout)

    for selector in (selectors.PollSelector, selectors.SelectSelector):
        monkeypatch.setattr(selector, "select", observe)
    with tempfile.TemporaryDirectory(dir="/tmp") as root, socketserver.ThreadingUnixStreamServer(
        str(Path(root) / "worker.sock"), None
    ) as server:
        with pytest.raises(PollObserved) as default:
            server.serve_forever()
        assert 0 < default.value.args[0] <= 0.01
        with pytest.raises(PollObserved) as explicit:
            server.serve_forever(poll_interval=0.25)
        assert explicit.value.args == (0.25,)


@pytest.fixture(scope="module")
def database():
    yield from current_service_database()


@pytest.fixture(scope="module")
def connect(database):
    psycopg2, dsn = database
    return lambda: psycopg2.connect(**dsn)


_SHARED_OBJECTS: Dict[str, Path] = {}


def shared_objects_root(tmp_path: Path, key: str, connect) -> Path:
    """One object store per database, like production's single bucket: a king
    entering from an earlier round must find that round's package objects.
    ``key`` separates harness families. The actual database identity also
    scopes the bucket: independent fixtures can reuse a family and round ID
    with different benchmark bytes. Connector identity or the temporary-path
    parent cannot distinguish those databases reliably.
    """

    connection = connect()
    try:
        with connection.cursor() as cursor:
            # Disposable fixtures connect as postgres. The cluster identifier
            # and database OID identify the same database even through distinct
            # connector functions, and distinguish a reused port or DB name.
            cursor.execute(
                "SELECT system_identifier::text, "
                "(SELECT oid::text FROM pg_database WHERE datname=current_database()) "
                "FROM pg_control_system()"
            )
            database_identity = cursor.fetchone()
    finally:
        connection.close()
    key += "-" + hashlib.sha256(repr(database_identity).encode()).hexdigest()[:24]

    root = _SHARED_OBJECTS.get(key)
    if root is None or not root.exists():
        root = tmp_path.parent / ("lab-arena-shared-objects-" + key)
        root.mkdir(parents=True, exist_ok=True)
        _SHARED_OBJECTS[key] = root
    return root


class Harness:
    def __init__(self, connect, tmp_path: Path, *, challengers: List[str], runners: List[str]):
        self.connect = connect
        self.tmp = tmp_path
        self.clock = FakeClock(datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc))
        self.signer = signing.LocalSigner.generate()
        self.objects_root = shared_objects_root(tmp_path, self.objects_key(), connect)
        self.objects = FixtureObjectStore(self.objects_root)
        self.runner_keys = [keypair("svc-runner-" + name).ss58_address for name in runners]
        self.chain = FakeChain(self.runner_keys)
        self.flavors: Dict[str, str] = {}
        self.broken: set = set()
        self.challengers = challengers
        self.baseline_hotkey = keypair("svc-baseline").ss58_address
        self.max_challengers = contracts.MAX_CHALLENGERS
        self.daily_cutoff_hour_utc = None  # set to enable automatic daily round creation
        self.banned: List[str] = []  # the live ban list the service reads
        self.api_factory = None  # runners talk to the service in-process unless a test supplies an API client
        self.baseline_source = flavor_source_archive("PublicBaseline")
        self.sandbox = ModelSandbox(
            flavor_by_submission=self.flavors, broken_submissions=self.broken
        )
        self.service = self.build_service()

    def objects_key(self) -> str:
        return "psycopg"

    def make_store(self) -> ArenaStore:
        prepare_current_service_reads(self.connect, include_round_reads=False)
        store = ArenaStore(PsycopgTransport(self.connect), lease_ttl_seconds=420)
        if _SERVICE_TRANSPORTS is not None:
            _SERVICE_TRANSPORTS.append(store._transport)
        return store

    def build_service(self) -> svc.ArenaService:
        store = self.make_store()
        harness = self
        credential_manager = FakeCredentialManager()
        payer = submission_runtime.SubmissionProviderKeys(
            store=store,
            credentials=credential_manager,
            organizer_keys=CANARY_KEYS,
        )
        self.review_transport = FakeProviderTransport()

        def broker_factory(service, round_row):
            return br.Broker(
                store=store,
                key_for=lambda provider: CANARY_KEYS[provider],
                credential_for=payer.credential_for,
                funding_source_for=payer.funding_source_for,
                price_table=price_table(),
                judge_models=round_row["configuration_doc"]["scorer_policy"]["judge_models"],
                transport=FakeProviderTransport(),
                clock=harness.clock,
            )

        config = svc.ServiceConfig(
            mode="live", store=store, object_store=self.objects, signer=self.signer, chain=self.chain, verify_signature=wallet_verify,
            daily_icp_source=lambda **kwargs: {
                "status": "ready",
                "set_id": int(kwargs["set_id"]),
                "icps": daily_icps(),
            },
            banned_hotkeys_source=lambda: list(harness.banned),
            broker_factory=broker_factory,
            defaults=svc.RoundDefaults(
                benchmark_icp_count=20, promotion_margin=1.0,
                checkpoint_deadline_enabled=False, runner_slot_ceiling=8,
                integrity_from="2000-01-01T00:00:00Z", normalize_intent_scale=False,
                runner_hotkeys=tuple(self.runner_keys), baseline_hotkey=self.baseline_hotkey,
                baseline_source_url=svc.DEFAULT_BASELINE_SOURCE_URL,
                max_challengers=self.max_challengers, daily_cutoff_hour_utc=self.daily_cutoff_hour_utc,
                scorer_image_digest=SCORER_IMAGE_DIGEST, scorer_image_reference=SCORER_IMAGE_REFERENCE,
            ),
            clock=self.clock,
            baseline_source_fetcher=lambda _url, _limit: self.baseline_source,
            credential_manager=credential_manager,
            code_reviewer=SubmissionCodeReviewer(
                store=store,
                objects=self.objects,
                credential_for=payer.code_review_key,
                price_table=price_table(),
                transport=self.review_transport,
            ),
        )
        return svc.ArenaService(config)

    def submit(self, flavor: str, round_id: str, *, miner_label: str = "") -> str:
        """Reserve, upload, and finalize source through the signed miner API.

        ``miner_label`` picks the submitting hotkey (default: one per flavor),
        so a test can resubmit fresh source under an existing miner.
        """

        # Signed fixture submissions use the same current time as the real
        # disposable database. Tests may still set a later boundary explicitly.
        if self.clock() < datetime.now(timezone.utc):
            self.clock.now = datetime.now(timezone.utc)
        schedule = self.service.store.get_round(round_id)["configuration_doc"]["schedule"]
        submission_open = datetime.strptime(schedule["submission_open"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        if self.clock() < submission_open:
            self.clock.advance_to(schedule["submission_open"])
        miner = keypair("svc-miner-" + (miner_label or flavor))
        # Admitted fixture miners have finalized identities. Negative API tests
        # still construct their own unregistered and wrong-owner identities.
        if miner.ss58_address not in self.chain.registered:
            self.chain.registered.append(miner.ss58_address)
        payload = flavor_source_archive(flavor)
        facts = source_bundle.validate_source_archive(payload)
        presign = contracts.build_signed_request(
            scope=contracts.SCOPE_SUBMISSION_PRESIGN,
            round_id=round_id,
            hotkey=miner.ss58_address,
            body={
                "source_size_bytes": facts["source_size_bytes"],
                "consent": {"public_rerun": True},
            },
            timestamp=int(self.clock().timestamp()),
            sign_message=lambda message: miner.sign(message.encode()).hex(),
        )
        target = self.service.handle_submission_presign(presign)
        self.flavors[target["submission_id"]] = flavor
        self.objects.put(target["source_ref"], payload)
        finalize = contracts.build_signed_request(
            scope=contracts.SCOPE_SUBMISSION_FINALIZE,
            round_id=round_id,
            hotkey=miner.ss58_address,
            body={
                "submission_id": target["submission_id"],
                "source_ref": target["source_ref"],
                "source_size_bytes": facts["source_size_bytes"],
                "credentials": {
                    "openrouter_api_key": CANARY_OPENROUTER_KEY,
                    "openrouter_management_key": CANARY_OPENROUTER_MANAGEMENT_KEY,
                    "deepline_api_key": CANARY_DEEPLINE_KEY,
                },
            },
            timestamp=int(self.clock().timestamp()),
            sign_message=lambda message: miner.sign(message.encode()).hex(),
        )
        result = self.service.handle_submission_finalize(target["submission_id"], finalize)
        assert result["status"] == "accepted", result
        self.service.review_pending_submissions()
        row = self.service.store.get_submission(target["submission_id"])
        assert (
            row["status"] == "accepted"
            and row["source_ref"] == target["source_ref"]
            and row["code_review_status"] == "passed"
        ), row
        return target["submission_id"]

    def runner(self, index: int, parallel: int = 4) -> rn.Runner:
        kp = keypair("svc-runner-" + ["alpha", "beta", "gamma"][index])
        cache = FakeExportImageCache(
            self.tmp / ("images-%d" % index),
            lambda reference, digest, target: (target / "rootfs").mkdir(),
            # This fixture exports empty roots, not production-sized images.
            max_bytes=1024 * 1024,
        )
        api = self.api_factory() if self.api_factory else InProcessApi(self.service)
        source_cache = rn.SourceCache(
            self.tmp / ("sources-%d" % index),
            api.source,
            dependency_installer=lambda _requirements, _target: None,
        )
        config = rn.RunnerConfig(
            round_id=self.round_id, identity=rn.RunnerIdentity(hotkey=kp.ss58_address, sign=lambda m, kp=kp: kp.sign(m.encode()).hex()), api=api, sandbox_runtime=self.sandbox,
            image_cache=cache, source_cache=source_cache, work_dir=self.tmp / ("work-%d" % index), max_parallel_runs=parallel, evaluation_date="2026-09-02", clock=self.clock,
            completion_retry_seconds=(0.0, 0.0),  # retries without waiting in tests
        )
        (self.tmp / ("work-%d" % index)).mkdir(exist_ok=True)
        return rn.Runner(config)

    def run_stage_with_runners(self, count: int = 2) -> None:
        # PostgreSQL owns lease expiry and uses its real clock. Align the fake
        # service clock while runners hold leases, then restore the scheduled
        # round time used by the transition tests.
        scheduled_now = self.clock.now
        self.clock.now = datetime.now(timezone.utc)
        runners = [self.runner(i) for i in range(count)]
        try:
            while any(r.run_once() for r in runners):
                pass
        finally:
            for r in runners:
                r.close()
            self.clock.now = scheduled_now
        abandoned = [c for r in runners for c in r.completed if c.get("error")]
        assert not abandoned, "runners abandoned work: %s; api errors: %s" % (abandoned[:3], InProcessApi.errors[:3])

    def advance_until(self, target: str, *, runners: int = 2, max_steps: int = 60) -> Dict[str, Any]:
        """Drive the round to ``target``; validators claim and score whenever a scoring window is open."""

        result: Dict[str, Any] = {}
        for _ in range(max_steps):
            status = self.status()
            if status == target:
                return result
            if status in ("stage1", "stage1_scoring", "stage2", "stage2_scoring"):
                self.run_stage_with_runners(runners)
            if status == "stage1_scored":
                self.clock.advance_to(self.schedule()["stage_2_start"])
            result = self.service.advance_round(self.round_id)
            assert result.get("status") not in ("cancelled", "terminal", "retry", "stale"), (status, result)
        raise AssertionError("round did not reach %s (at %s)" % (target, self.status()))

    def schedule(self):
        return self.service.store.get_round(self.round_id)["configuration_doc"]["schedule"]

    def status(self):
        return self.service.store.get_round(self.round_id)["status"]


def test_startup_checks_require_the_current_arena_schema(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    checks = harness.service.startup_checks()
    assert checks["schema_version"] == 197
    assert checks["database_identity"]["current_user"] == "lab_arena_service"


def test_benchmark_commit_refreshes_a_delayed_open_round_scorer_before_jobs(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=["Refresh"], runners=["alpha"])
    cutoff = datetime.now(timezone.utc) + timedelta(minutes=30)
    configuration = harness.service.create_round(
        cutoff, round_id="arena-2026-09-25-refresh"
    )
    submission_id = harness.submit("Refresh", "arena-2026-09-25-refresh")
    accepted = harness.service.store.get_submission(submission_id)
    accepted_source = harness.objects.get(accepted["source_ref"])
    prepared_review = code_review.prepare_request(accepted_source)
    assert harness.review_transport.review_requests == [
        prepared_review.parameters
    ]
    assert harness.service.store.list_runs("arena-2026-09-25-refresh") == []
    new_digest = "sha256:" + "6" * 64
    new_reference = "arena.example/lab-arena/judge@" + new_digest
    harness.service.config.defaults = replace(
        harness.service.config.defaults,
        scorer_image_digest=new_digest,
        scorer_image_reference=new_reference,
    )
    harness.round_id = "arena-2026-09-25-refresh"
    harness.clock.advance_to(configuration["schedule"]["submission_cutoff"])
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    committed = harness.service.store.get_round(harness.round_id)
    assert committed["status"] == "committed"
    assert committed["configuration_doc"] == {
        **configuration,
        "scorer_image_digest": new_digest,
        "scorer_image_reference": new_reference,
    }
    frozen = harness.service.store.get_submission(submission_id)
    assert frozen["status"] == "frozen"
    assert frozen["source_ref"] == accepted["source_ref"]
    assert frozen["submission_doc"] == accepted["submission_doc"]
    assert harness.objects.get(frozen["source_ref"]) == accepted_source
    assert harness.service.store.list_runs(harness.round_id) == []


def test_benchmark_commit_rejects_an_invalid_current_scorer_before_freeze(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    cutoff = datetime.now(timezone.utc) + timedelta(hours=12)
    configuration = harness.service.create_round(
        cutoff, round_id="arena-2026-09-26-badscorer"
    )
    harness.service.config.defaults = replace(
        harness.service.config.defaults,
        scorer_image_digest="sha256:" + "6" * 64,
        scorer_image_reference="arena.example/lab-arena/judge@sha256:" + "7" * 64,
    )
    harness.round_id = "arena-2026-09-26-badscorer"
    harness.clock.advance_to(configuration["schedule"]["submission_cutoff"])
    with pytest.raises(svc.ServiceError, match="scorer_image_invalid"):
        harness.service.commit_benchmark(harness.round_id)
    row = harness.service.store.get_round(harness.round_id)
    assert row["status"] == "open"
    assert row["configuration_doc"] == configuration
    assert harness.service.store.list_submissions(harness.round_id) == []
    assert harness.service.store.list_runs(harness.round_id) == []


@pytest.mark.parametrize(
    "missing_key", ["execution_cap_microusd", "cost_per_company_microusd"]
)
def test_missing_live_cost_policy_is_rejected_before_work_without_mutation(
    connect, tmp_path, missing_key
):
    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    cutoff = datetime.now(timezone.utc) + timedelta(hours=12)
    template = harness.service.create_round(
        cutoff, round_id="arena-2026-09-26-costtemplate"
    )
    suffix = "execution" if missing_key == "execution_cap_microusd" else "company"
    round_id = "arena-2026-09-26-missing" + suffix
    malformed = {**template, "round_id": round_id}
    malformed.pop(missing_key)
    if missing_key == "cost_per_company_microusd":
        # Current integrity SQL rejects this omission before the malformed
        # configuration can become a stored round.
        from lab_arena.store import ArenaStoreError
        with pytest.raises(ArenaStoreError, match="lab_arena_integrity_configuration_invalid"):
            harness.service.store.create_round(round_id, malformed)
        assert harness.service.store.get_round(round_id) is None
        assert harness.service.store.list_submissions(round_id) == []
        assert harness.service.store.list_runs(round_id) == []
        return
    assert harness.service.store.create_round(round_id, malformed)["status"] == "created"
    before = harness.service.store.get_round(round_id)

    with pytest.raises(svc.ServiceError, match="round_cost_policy_missing"):
        harness.service.commit_benchmark(round_id)

    assert harness.service.store.get_round(round_id) == before
    assert harness.service.store.list_submissions(round_id) == []
    assert harness.service.store.list_runs(round_id) == []


def test_operator_hold_freezes_open_round_without_starting_work(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=["Frozen"], runners=["alpha"])
    configuration = harness.service.create_round(
        datetime.now(timezone.utc) + timedelta(minutes=30),
        round_id="arena-2026-10-10",
    )
    harness.round_id = configuration["round_id"]
    challenger_id = harness.submit("Frozen", harness.round_id)
    frozen_scorer = harness.service.config.defaults.scorer_image_digest
    schedule = configuration["schedule"]
    with connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute("UPDATE public.lab_arena_restart_claim_control "
                           "SET operator_paused=true,pause_reason='test',actor_ref='test' "
                           "WHERE singleton")
    try:
        harness.clock.advance_to(schedule["submission_cutoff"])
        assert harness.service.advance_round(harness.round_id)["status"] == "ok"
        row = harness.service.store.get_round(harness.round_id)
        assert row["status"] == "committed"
        assert row["icp_set_date"] == schedule["submission_open"][:10]
        assert row["configuration_doc"]["scorer_image_digest"] == frozen_scorer
        assert {p["submission_id"] for p in row["participants"]} == {
            challenger_id, "baseline-2026-10-10"
        }
        assert harness.service.benchmark_icps(harness.round_id) == daily_icps()
        assert harness.service.store.list_runs(harness.round_id) == []
        assert harness.service.advance_round(harness.round_id) == {
            "status": "paused", "round_status": "committed"
        }
        assert harness.service.store.list_runs(harness.round_id) == []
    finally:
        with connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute("UPDATE public.lab_arena_restart_claim_control "
                               "SET operator_paused=false,pause_reason='',actor_ref='' "
                               "WHERE singleton")


def test_operator_hold_survives_scoring_deadline_then_normal_round_publishes(
    connect, tmp_path
):
    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    configuration = harness.service.create_round(
        datetime.now(timezone.utc) + timedelta(minutes=30),
        round_id="arena-2026-10-09",
    )
    harness.round_id = configuration["round_id"]
    schedule = harness.service.store.get_round(harness.round_id)["configuration_doc"]["schedule"]
    harness.clock.advance_to(schedule["submission_cutoff"])
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    assert harness.service.advance_round(harness.round_id)["assignments"] == 10
    harness.run_stage_with_runners(1)
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    assert harness.service.advance_round(harness.round_id)["assignments"] == 10
    assert harness.status() == "stage1_scoring"

    with connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute("UPDATE public.lab_arena_restart_claim_control "
                           "SET operator_paused=true,pause_reason='test',actor_ref='test' "
                           "WHERE singleton")
    before_runs = harness.service.store.list_runs(harness.round_id)
    harness.clock.advance_to(schedule["stage_1_scoring_close"])
    for _ in range(3):
        assert harness.service.advance_round(harness.round_id) == {
            "status": "paused", "round_status": "stage1_scoring"
        }
    assert harness.status() == "stage1_scoring"
    assert harness.service.store.list_runs(harness.round_id) == before_runs
    assert all(row["per_icp_score"] is None for row in before_runs)
    assert harness.service.store.get_round(harness.round_id)["published_at"] is None

    with connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute("UPDATE public.lab_arena_restart_claim_control "
                           "SET operator_paused=false,pause_reason='',actor_ref='' "
                           "WHERE singleton")
    harness.clock.now = datetime.fromisoformat(
        schedule["stage_1_scoring_close"].replace("Z", "+00:00")
    ) - timedelta(minutes=1)
    harness.advance_until("published", runners=1)
    assert harness.status() == "published"


def test_round_advances_from_cutoff_on_readiness_without_nominal_idle_gaps(
    connect, tmp_path
):
    """Start fields budget capacity but do not idle between ready phases."""

    harness = Harness(
        connect,
        tmp_path,
        challengers=["Continuous"],
        runners=["alpha"],
    )
    service = harness.service
    harness.chain.epoch = 24780
    whole_second_schedule = service.build_schedule

    def postgres_fractional_schedule(cutoff):
        schedule = whole_second_schedule(cutoff)
        for field in (
            "stage_1_scoring_close",
            "stage_2_start",
            "stage_2_close",
            "final_scoring_close",
            "publication_deadline",
        ):
            schedule[field] = schedule[field].removesuffix("Z") + ".191883Z"
        return schedule

    service.build_schedule = postgres_fractional_schedule
    configuration = service.create_round(
        datetime.now(timezone.utc) + timedelta(minutes=30),
        round_id="arena-2026-09-27-continuous",
    )
    harness.round_id = configuration["round_id"]
    challenger_id = harness.submit("Continuous", harness.round_id)
    schedule = harness.schedule()
    assert all(
        schedule[field].endswith(".191883Z")
        for field in (
            "stage_1_scoring_close",
            "stage_2_start",
            "stage_2_close",
            "final_scoring_close",
            "publication_deadline",
        )
    )
    assert all(
        "." not in schedule[field]
        for field in ("submission_open", "submission_cutoff", "stage_1_start")
    )
    cutoff = datetime.strptime(
        schedule["submission_cutoff"], "%Y-%m-%dT%H:%M:%SZ"
    ).replace(tzinfo=timezone.utc)

    harness.clock.now = cutoff - timedelta(microseconds=1)
    assert service.advance_round(harness.round_id) == {
        "status": "waiting",
        "round_status": "open",
    }
    assert harness.status() == "open"
    assert service.store.list_runs(harness.round_id) == []
    with pytest.raises(svc.ServiceError) as private_bank:
        service.public_benchmark(harness.round_id)
    assert private_bank.value.code == "benchmark_not_public"
    with pytest.raises(svc.ServiceError) as private_source:
        service.public_submission_code(challenger_id)
    assert private_source.value.code == "source_not_public"
    with pytest.raises(svc.ServiceError) as private_results:
        service.public_results(harness.round_id, challenger_id)
    assert private_results.value.code == "results_not_public"

    harness.clock.now = cutoff
    committed = service.advance_round(harness.round_id)
    assert committed["status"] == "ok"
    frozen = service.store.get_round(harness.round_id)
    participants = list(frozen["participants"])
    assert len(participants) == 2
    assert len(service.public_benchmark(harness.round_id)["icps"]) == (
        contracts.BENCHMARK_ICP_COUNT
    )
    with pytest.raises(svc.ServiceError) as still_private_source:
        service.public_submission_code(challenger_id)
    assert still_private_source.value.code == "source_not_public"
    with pytest.raises(svc.ServiceError) as still_private_results:
        service.public_results(harness.round_id, challenger_id)
    assert still_private_results.value.code == "results_not_public"
    assert harness.clock.now < datetime.strptime(
        schedule["stage_1_start"], "%Y-%m-%dT%H:%M:%SZ"
    ).replace(tzinfo=timezone.utc)

    opened = service.advance_round(harness.round_id)
    assert opened["assignments"] == contracts.STAGE_1_ICP_COUNT * len(participants)
    assert harness.status() == "stage1"
    assert service.advance_round(harness.round_id) == {
        "status": "waiting",
        "round_status": "stage1",
    }
    assert service.store.list_runs(harness.round_id, stage=2) == []

    harness.run_stage_with_runners(1)
    assert service.advance_round(harness.round_id)["status"] == "ok"
    scoring_opened = service.advance_round(harness.round_id)
    assert scoring_opened["assignments"] == (
        contracts.STAGE_1_ICP_COUNT * len(participants)
    )
    harness.run_stage_with_runners(1)
    assert service.advance_round(harness.round_id)["round_status"] == "stage1_judged"
    assert service.advance_round(harness.round_id)["status"] == "ok"
    assert harness.status() == "stage1_scored"
    assert harness.clock.now < datetime.fromisoformat(
        schedule["stage_2_start"].replace("Z", "+00:00")
    )

    configuration_before_restart = service.store.get_round(harness.round_id)[
        "configuration_doc"
    ]
    submissions_before_restart = service.store.list_submissions(harness.round_id)
    stage_one_runs_before_restart = service.store.list_runs(
        harness.round_id, stage=1
    )
    frozen_source_bytes = {
        participant["submission_id"]: harness.objects.get(participant["source_ref"])
        for participant in participants
    }

    harness.service = harness.build_service()
    service = harness.service
    stage_two = service.advance_round(harness.round_id)
    assert stage_two["assignments"] == contracts.STAGE_2_ICP_COUNT * len(participants)
    assert stage_two["assignments"] == 20
    assert harness.status() == "stage2"
    assert service.advance_round(harness.round_id) == {
        "status": "waiting",
        "round_status": "stage2",
    }
    assert len(service.store.list_runs(harness.round_id, stage=2, kind="execute")) == 20
    assert service.store.get_round(harness.round_id)["configuration_doc"] == (
        configuration_before_restart
    )
    assert service.store.list_submissions(harness.round_id) == (
        submissions_before_restart
    )
    assert service.store.list_runs(harness.round_id, stage=1) == (
        stage_one_runs_before_restart
    )
    assert {
        participant["submission_id"]: harness.objects.get(participant["source_ref"])
        for participant in participants
    } == frozen_source_bytes
    harness.advance_until("published", runners=1)
    assert harness.clock.now < datetime.fromisoformat(
        schedule["stage_2_start"].replace("Z", "+00:00")
    )

    published = service.store.get_round(harness.round_id)
    assert published["configuration_doc"] == configuration_before_restart
    assert published["benchmark_ref"] == frozen["benchmark_ref"]
    assert published["participants"] == participants
    for participant in participants:
        execute_runs = service.store.list_runs(
            harness.round_id,
            submission_id=participant["submission_id"],
            kind="execute",
        )
        assert len(execute_runs) == contracts.BENCHMARK_ICP_COUNT
        assert {run["icp_position"] for run in execute_runs} == set(
            range(contracts.BENCHMARK_ICP_COUNT)
        )
        public = service.public_results(
            harness.round_id, participant["submission_id"]
        )
        assert len(public["scores"]["stage_1"] + public["scores"]["stage_2"]) == (
            contracts.BENCHMARK_ICP_COUNT
        )
        assert float(public["submission_scores"]["final"]) > 0
    assert service.public_submission_code(challenger_id)["files"]


def test_full_round_publishes_results_and_next_day_uses_the_public_baseline(connect, tmp_path):
    """A crowned source is promoted before it becomes tomorrow's baseline."""

    harness = Harness(connect, tmp_path, challengers=["Alpha", "Bravo", "Charlie"], runners=["alpha", "beta"])
    participants = _start_round(harness, day=1, epoch=24800)
    round_id = harness.round_id
    _run_stage_one_to_scoring(harness, participants, runners=2)
    harness.advance_until("published", runners=2)

    first = harness.service.store.get_round(round_id)
    assert first["king_outcome"] == "crowned"
    assert first["king_hotkey"]
    assert len(first["publication_doc"]["stage1_ranking"]) == participants - 1
    assert len(first["finalists"]) == participants - 1
    assert len(first["publication_doc"]["final_ranking"]) == participants
    assert len(harness.service.store.list_runs(round_id, stage=1, kind="execute")) == contracts.STAGE_1_ICP_COUNT * participants
    assert len(harness.service.store.list_runs(round_id, stage=2, kind="execute")) == contracts.STAGE_2_ICP_COUNT * participants

    decision = first["publication_doc"]["king_decision"]
    winner_submission_id = decision["winner_submission_id"]
    winner_flavor = harness.flavors[winner_submission_id]
    repository_root = tmp_path / "promotion-repository"
    repository_root.mkdir()
    remote = promotion_repository(repository_root)
    harness.service._config.baseline_promoter_factory = lambda: GitPromoter(
        str(remote), tmp_path / "promotion-objects"
    )

    def promoted_baseline(_url, _limit):
        return subprocess.run(
            ("git", "--git-dir", str(remote), "archive", "--format=tar.gz", "lab"),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout

    harness.service._config.baseline_source_fetcher = promoted_baseline
    published_at = datetime.fromisoformat(
        str(first["published_at"]).replace("Z", "+00:00")
    )
    harness.clock.now = published_at - timedelta(microseconds=1)
    assert harness.service.promote_pending_baselines() == {"status": "source_private", "promoted": 0}
    assert harness.service.store.get_round(round_id)["baseline_promoted_at"] is None
    harness.clock.now = published_at
    assert harness.service.promote_pending_baselines() == {"status": "ok", "promoted": 1}
    promoted_source = promoted_baseline("", source_bundle.MAX_SOURCE_ARCHIVE_BYTES)
    with tarfile.open(fileobj=io.BytesIO(promoted_source), mode="r:gz") as archive:
        assert archive.extractfile("flavor.txt").read().decode("utf-8") == winner_flavor

    # A later round freezes the newly promoted source under the organizer's
    # baseline identity. The winning miner remains the reward payee identity.
    harness.clock.now = datetime.now(timezone.utc)
    harness.chain.epoch = 24820
    configuration = harness.service.create_round(
        datetime.now(timezone.utc) + timedelta(minutes=30),
        round_id="arena-2026-10-02",
    )
    harness.round_id = configuration["round_id"]
    harness.submit("Delta", harness.round_id)
    harness.clock.advance_to(harness.schedule()["submission_cutoff"])
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    second = harness.service.store.get_round(harness.round_id)
    king = next(participant for participant in second["participants"] if participant["is_king"])
    assert king["miner_hotkey"] == harness.baseline_hotkey
    assert king["miner_hotkey"] != first["king_hotkey"]
    baseline_submission = harness.service.store.get_submission(king["submission_id"])
    frozen_source = harness.objects.get(baseline_submission["source_ref"])
    with tarfile.open(fileobj=io.BytesIO(frozen_source), mode="r:gz") as archive:
        assert archive.extractfile("flavor.txt").read().decode("utf-8") == winner_flavor

    _run_stage_one_to_scoring(harness, len(second["participants"]), runners=2)
    harness.advance_until("published", runners=2)
    second = harness.service.store.get_round(harness.round_id)
    assert second["king_outcome"] in ("crowned", "no_king")
    decision = second["publication_doc"]["king_decision"]
    winner = decision["winner_submission_id"] or second["publication_doc"][
        "final_ranking"
    ][0]["submission_id"]
    public = harness.service.public_results(harness.round_id, winner)
    assert len(public["scores"]["stage_1"]) + len(public["scores"]["stage_2"]) == 20
    disclosed = harness.service.public_benchmark(harness.round_id)
    assert {item["icp_position"] for item in disclosed["icps"]} == {
        item["icp_position"] for item in public["scores"]["stage_1"] + public["scores"]["stage_2"]
    }
    assert public["submission_scores"]["final"] is not None
    assert_canary_absent(harness, connect)


@pytest.fixture
def isolated_lifecycle_connect():
    """Independent lifecycles cannot inherit another test's future champion.

    Keep each test's real SQL, promotion, disclosure and billing guards. Tests
    that create two rounds still use this same disposable database throughout.
    """
    generator = current_service_database()
    try:
        psycopg2, dsn = next(generator)
        yield lambda: psycopg2.connect(**dsn)
    finally:
        generator.close()


def _make_pending_judge_retries_ready(harness):
    """Age only disposable pending score retries past their real SQL backoff."""
    with harness.connect() as connection, connection.cursor() as cursor:
        cursor.execute("SELECT to_jsonb(r) FROM public.lab_arena_runs r "
                       "WHERE round_id=%s AND kind='score' AND status='pending' "
                       "AND attempt>1 ORDER BY run_id FOR UPDATE", (harness.round_id,))
        before = [row[0] for row in cursor.fetchall()]
        assert before and all(row['kind'] == 'score' and row['status'] == 'pending'
                              and row['attempt'] > 1 for row in before)
        ids = [row['run_id'] for row in before]
        cursor.execute("SET LOCAL session_replication_role=replica")
        cursor.execute("UPDATE public.lab_arena_runs SET created_at="
                       "clock_timestamp()-interval '20 minutes' WHERE run_id=ANY(%s) "
                       "AND kind='score' AND status='pending' AND attempt>1", (ids,))
        assert cursor.rowcount == len(before)
        cursor.execute("SET LOCAL session_replication_role=origin")
        cursor.execute("SELECT to_jsonb(r) FROM public.lab_arena_runs r "
                       "WHERE run_id=ANY(%s) ORDER BY run_id", (ids,))
        after = [row[0] for row in cursor.fetchall()]
        assert [{k:v for k,v in row.items() if k != 'created_at'} for row in after] == [
            {k:v for k,v in row.items() if k != 'created_at'} for row in before]


def test_driver_discovers_an_older_live_round_through_unrelated_history_and_publishes(
    connect, tmp_path
):
    """The production history shape cannot hide a full baseline-only round."""

    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    harness.clock.now = datetime.now(timezone.utc)
    service = harness.service
    for active in service.active_rounds():
        service.cancel(active["round_id"], svc.CANCEL_REASONS["operator"])

    harness.chain.epoch = 24950
    cutoff = datetime.now(timezone.utc) + timedelta(hours=12)
    configuration = service.create_round(
        cutoff, round_id="arena-2026-12-29-discovery"
    )
    harness.round_id = configuration["round_id"]
    schedule = dict(configuration["schedule"])

    history_ids = []
    for index in range(25):
        round_id = "arena-2026-12-30-h%02d" % index
        history_configuration = dict(configuration)
        history_configuration["round_id"] = round_id
        history_configuration["mode"] = "live" if index < 21 else "shadow"
        history_configuration["rewards_enabled"] = False
        assert service.store.create_round(round_id, history_configuration)["status"] == "created"
        assert service.store.cancel_round(
            round_id, svc.CANCEL_REASONS["operator"]
        )["status"] == "cancelled"
        history_ids.append(round_id)

    hidden = service.store.get_round(harness.round_id)
    assert hidden["status"] == "open"
    assert hidden["configuration_doc"]["schedule"] == schedule
    assert service.current_round()["round_id"] == harness.round_id
    assert service.open_round()["round_id"] == harness.round_id
    assert [row["round_id"] for row in service.active_rounds()] == [harness.round_id]

    harness.clock.advance_to(schedule["submission_cutoff"])
    outcome = arena_driver.drive_once(service)
    assert outcome == "advanced %s" % harness.round_id
    committed = service.store.get_round(harness.round_id)
    assert committed["status"] == "committed"
    assert committed["configuration_doc"]["schedule"] == schedule
    participants = committed["participants"]
    assert len(participants) == 1 and participants[0]["is_king"] is True
    harness.flavors[participants[0]["submission_id"]] = "PublicBaseline"

    _run_stage_one_to_scoring(harness, participants=1, runners=1)
    harness.advance_until("published", runners=1)

    published = service.store.get_round(harness.round_id)
    execute_runs = service.store.list_runs(harness.round_id, kind="execute")
    score_runs = service.store.list_runs(harness.round_id, kind="score")
    assert published["status"] == "published"
    assert published["configuration_doc"]["schedule"] == schedule
    assert len(execute_runs) == contracts.BENCHMARK_ICP_COUNT
    assert len(score_runs) == contracts.BENCHMARK_ICP_COUNT
    assert all(run["status"] == "accepted" for run in execute_runs + score_runs)
    public = service.public_results(harness.round_id, participants[0]["submission_id"])
    assert len(public["scores"]["stage_1"]) + len(public["scores"]["stage_2"]) == 20
    assert {
        item["icp_position"]
        for item in public["scores"]["stage_1"] + public["scores"]["stage_2"]
    } == set(service._public_icp_disclosure(published)["public_positions"])
    assert all(service.store.get_round(round_id)["status"] == "cancelled" for round_id in history_ids)
    assert_canary_absent(harness, connect)


def test_all_failed_baseline_keeps_zero_rows_and_cancels_before_publication(
    connect, tmp_path
):
    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    prior_published = harness.service.latest_published_round()
    _start_round(harness, day=7, epoch=24840)
    participants = harness.service.store.get_round(harness.round_id)["participants"]
    baseline = next(
        participant for participant in participants if participant["is_king"]
    )
    harness.broken.add(baseline["submission_id"])

    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    harness.advance_until("scored", runners=1)
    assert harness.service.publish(harness.round_id) == {
        "status": "retry", "round_status": "scored", "reason": "baseline_incomplete"
    }
    harness.clock.advance_to(harness.schedule()["publication_deadline"])
    assert harness.service.publish(harness.round_id)["status"] == "cancelled"

    runs = harness.service.store.list_runs(
        harness.round_id,
        submission_id=baseline["submission_id"],
        kind="execute",
    )
    scored = [run for run in runs if run["per_icp_score"] is not None]
    assert len(scored) == contracts.BENCHMARK_ICP_COUNT
    assert all(float(run["per_icp_score"]) == 0.0 for run in scored)
    row = harness.service.store.get_round(harness.round_id)
    assert row["publication_doc"] is None
    assert harness.service.latest_published_round() == prior_published


def test_partially_successful_baseline_retains_numeric_scores_without_publication(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    _start_round(harness, day=8, epoch=24860)
    participants = harness.service.store.get_round(harness.round_id)["participants"]
    baseline = next(
        participant for participant in participants if participant["is_king"]
    )
    original_run_icp = harness.sandbox.run_icp

    def run_icp(spec, **kwargs):
        if spec.source_dir is None:
            return original_run_icp(spec, **kwargs)
        document = json.loads(
            (spec.input_dir / runtime.INPUT_FILE_NAME).read_text(encoding="utf-8")
        )
        submission_id = spec.source_dir.parent.name.removeprefix("submission-")
        position = int(str(document["icp"]["icp_id"]).rsplit("_", 1)[-1]) - 1
        if submission_id == baseline["submission_id"] and position != 0:
            return runtime.fake_result(
                exit_code=1, output_bytes=None, stderr=b"model failure"
            )
        return original_run_icp(spec, **kwargs)

    harness.sandbox.run_icp = run_icp
    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    harness.advance_until("scored", runners=1)
    assert harness.service.publish(harness.round_id)["reason"] == "baseline_incomplete"
    scores = [run for run in harness.service.store.list_runs(
        harness.round_id, submission_id=baseline["submission_id"], kind="execute")
        if run.get("per_icp_score") is not None]
    assert len(scores) == 20
    assert sum(float(item["per_icp_score"]) == 0.0 for item in scores) == 19
    # Retain the full measured/model-caused score vector without final authority.
    all_runs = [item for item in harness.service.store.list_runs(harness.round_id, submission_id=baseline["submission_id"], kind="execute") if item.get("per_icp_score") is not None]
    expected = verify.stage_score(
        [float(item["per_icp_score"]) for item in all_runs], len(all_runs)
    )
    assert expected > 0
    before = harness.service.store.list_runs(harness.round_id)
    harness.clock.advance_to(harness.schedule()["publication_deadline"])
    assert harness.service.publish(harness.round_id)["status"] == "cancelled"
    row = harness.service.store.get_round(harness.round_id)
    assert row["publication_doc"] is None and row["reward_basis_doc"] is None
    assert harness.service.store.list_runs(harness.round_id) == before


def test_publish_rejects_a_forged_null_baseline_without_mutation(
    connect, tmp_path, monkeypatch
):
    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    _start_round(harness, day=31, epoch=24880)
    participants = harness.service.store.get_round(harness.round_id)["participants"]
    baseline = next(
        participant for participant in participants if participant["is_king"]
    )
    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    harness.advance_until("scored", runners=1)

    original_entries = harness.service._score_entries_from_runs

    def entries_with_invalid_baseline(round_row, positions, score_key, **kwargs):
        entries = original_entries(round_row, positions, score_key, **kwargs)
        if score_key == "final_score":
            entries = [
                {
                    **entry,
                    "final_score": (
                        None
                        if entry["submission_id"] == baseline["submission_id"]
                        else entry["final_score"]
                    ),
                }
                for entry in entries
            ]
        return entries

    monkeypatch.setattr(
        harness.service, "_score_entries_from_runs", entries_with_invalid_baseline
    )
    from lab_arena.store import ArenaStoreError
    before = harness.service.store.get_round(harness.round_id)
    before_runs = harness.service.store.list_runs(harness.round_id)
    with pytest.raises(ArenaStoreError, match="lab_arena_final_score_mismatch"):
        harness.service.publish(harness.round_id)
    assert harness.service.store.get_round(harness.round_id) == before
    assert harness.service.store.list_runs(harness.round_id) == before_runs
    assert before["publication_doc"] is None


def test_restart_finishes_a_partial_participant_freeze_without_changing_baseline(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=["Restart-A", "Restart-B"], runners=["alpha"])
    configuration = harness.service.create_round(
        datetime.now(timezone.utc) + timedelta(minutes=30),
        round_id="arena-2026-10-04-restart",
    )
    harness.round_id = configuration["round_id"]
    submitted = [harness.submit(flavor, harness.round_id) for flavor in harness.challengers]
    harness.clock.advance_to(harness.schedule()["submission_cutoff"])

    round_row = harness.service.store.get_round(harness.round_id)
    baseline = harness.service._initial_baseline(round_row)
    assert baseline["status"] == "accepted"
    assert harness.service.store.update_submission(
        harness.round_id,
        baseline["submission_id"],
        "accepted",
        "frozen",
        {"is_king": True},
    )["status"] == "ok"
    assert harness.service.store.update_submission(
        harness.round_id,
        submitted[0],
        "accepted",
        "frozen",
        {},
    )["status"] == "ok"

    harness.service = harness.build_service()
    committed = harness.service.commit_benchmark(harness.round_id)
    assert committed == {"status": "ok", "participants": 3}
    participants = harness.service.store.get_round(harness.round_id)["participants"]
    assert {item["submission_id"] for item in participants} == {
        baseline["submission_id"],
        *submitted,
    }
    kings = [item for item in participants if item["is_king"]]
    assert len(kings) == 1 and kings[0]["submission_id"] == baseline["submission_id"]
    harness.service.cancel(harness.round_id, sorted(svc.CANCEL_REASONS.values())[0])


def test_infrastructure_gap_cancels_and_model_failures_score_zero(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=["Echo", "Foxtrot"], runners=["alpha", "beta"])
    service = harness.service
    configuration = service.create_round(
        datetime.now(timezone.utc) + timedelta(minutes=30),
        round_id="arena-2026-10-05-gap",
    )
    harness.round_id = configuration["round_id"]
    for flavor in harness.challengers:
        harness.submit(flavor, harness.round_id)
    broken = next(
        submission_id for submission_id, flavor in harness.flavors.items() if flavor == "Foxtrot"
    )
    harness.broken.add(broken)
    harness.clock.advance_to(harness.schedule()["submission_cutoff"])
    assert service.advance_round(harness.round_id)["status"] == "ok"
    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert service.advance_round(harness.round_id)["status"] == "ok"
    participants = service.store.get_round(harness.round_id)["participants"]
    for participant in participants:
        harness.flavors.setdefault(participant["submission_id"], "PublicBaseline")

    assignments = contracts.STAGE_1_ICP_COUNT * len(participants)
    scheduled_now = harness.clock.now
    harness.clock.now = datetime.now(timezone.utc)
    runner = harness.runner(0, parallel=1)
    try:
        # Deliberately leave the other assignments unclaimed to model a gap.
        assert runner.run_once(max_claims=1) == 1
    finally:
        runner.close()
        harness.clock.now = scheduled_now
    harness.clock.advance_to(harness.schedule()["stage_1_close"])
    closed = service.advance_round(harness.round_id)
    assert closed["status"] == "ok" and harness.status() == "stage1_closed"
    plan = service.store.get_round(harness.round_id)["stage1_scoring_plan_doc"]
    assert plan["zero_rows"] == [] and len(plan["incomplete_rows"]) == assignments - 1
    assert all(run["per_icp_score"] is None for run in service.store.list_runs(
        harness.round_id, stage=1, kind="execute"))
    service.cancel(harness.round_id, svc.CANCEL_REASONS["operator"])

    # Model failure is a miner result. It records zeros when all infrastructure
    # work completes and does not cancel the round.
    harness.clock.now = datetime.now(timezone.utc)
    configuration = service.create_round(
        datetime.now(timezone.utc) + timedelta(minutes=30),
        round_id="arena-2026-10-06-zero",
    )
    harness.round_id = configuration["round_id"]
    harness.submit("EchoTwo", harness.round_id, miner_label="Echo")
    broken_submission = harness.submit("FoxtrotTwo", harness.round_id)
    broken = next(
        submission_id
        for submission_id, flavor in harness.flavors.items()
        if flavor == "FoxtrotTwo"
    )
    harness.broken.add(broken)
    harness.clock.advance_to(harness.schedule()["submission_cutoff"])
    assert service.advance_round(harness.round_id)["status"] == "ok"
    participants = service.store.get_round(harness.round_id)["participants"]
    for participant in participants:
        harness.flavors.setdefault(participant["submission_id"], "PublicBaseline")
    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert service.advance_round(harness.round_id)["assignments"] == contracts.STAGE_1_ICP_COUNT * len(participants)
    harness.run_stage_with_runners(1)
    assert service.advance_round(harness.round_id)["status"] == "ok"
    scoring_open = service.advance_round(harness.round_id)
    assert scoring_open["assignments"] < contracts.STAGE_1_ICP_COUNT * len(participants)
    harness.advance_until("stage1_scored", runners=1)

    failed = service.store.list_runs(
        harness.round_id,
        stage=1,
        submission_id=broken_submission,
        kind="execute",
    )
    assert all(run["terminal_cause"] == "model_error" for run in failed)
    scored_failures = [run for run in failed if run["per_icp_score"] is not None]
    assert len(scored_failures) == contracts.STAGE_1_ICP_COUNT
    assert all(float(run["per_icp_score"]) == 0.0 for run in scored_failures)
    other = [
        run for run in service.store.list_runs(harness.round_id, stage=1, kind="execute")
        if run["submission_id"] != broken_submission and run["per_icp_score"] is not None
    ]
    assert other and all(float(run["per_icp_score"]) > 0.0 for run in other)
    service.cancel(harness.round_id, sorted(svc.CANCEL_REASONS.values())[0])




def test_shadow_round_uses_the_same_two_stage_flow_without_rewards(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=["Tango", "Uniform", "Victor", "Whiskey"], runners=["alpha", "beta"])
    original_build = harness.build_service

    def build_shadow():
        live = original_build()
        return svc.ArenaService(svc.ServiceConfig(**{**live.config.__dict__, "mode": "shadow"}))

    harness.build_service = build_shadow
    harness.service = build_shadow()
    configuration = harness.service.create_round(
        datetime.now(timezone.utc) + timedelta(minutes=30),
        round_id="arena-2026-10-20-shadow",
    )
    assert configuration["mode"] == "shadow"
    assert configuration["rewards_enabled"] is False
    harness.round_id = configuration["round_id"]
    for flavor in harness.challengers:
        harness.submit(flavor, harness.round_id)
    harness.clock.advance_to(harness.schedule()["submission_cutoff"])
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    participants = harness.service.store.get_round(harness.round_id)["participants"]
    for participant in participants:
        harness.flavors.setdefault(participant["submission_id"], "PublicBaseline")
    _run_stage_one_to_scoring(harness, len(participants), runners=2)
    harness.advance_until("published", runners=2)

    row = harness.service.store.get_round(harness.round_id)
    assert row["status"] == "published"
    assert len(row["publication_doc"]["final_ranking"]) == len(participants)
    assert harness.service.public_reward_basis(harness.chain.epoch) is None


def test_startup_checks_fail_closed_and_a_banned_configured_runner_stops_round_creation(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=["Xray"], runners=["alpha", "beta"])
    banned_runner = harness.runner_keys[1]
    blocked = svc.ArenaService(svc.ServiceConfig(**{**harness.service.config.__dict__, "banned_hotkeys_source": lambda: [banned_runner]}))
    # Rounds left open by earlier tests in this shared database are cancelled first.
    for row in blocked.store.list_rounds():
        if row["status"] not in ("published", "cancelled"):
            blocked.store.cancel_round(row["round_id"], "operator")
    checks = blocked.startup_checks()
    assert checks["database_identity"]["current_user"] == "lab_arena_service" and checks["current_round"] is None
    with pytest.raises(svc.ServiceError, match="runner_banned"):
        blocked.create_round(datetime(2026, 9, 25, 0, 0, tzinfo=timezone.utc))
    # A broken object store fails startup.
    class BrokenObjects:
        def put(self, ref, data):
            raise OSError("bucket unavailable")

        def get(self, ref):
            raise OSError("bucket unavailable")

    with pytest.raises(svc.ServiceError, match="object_store_unavailable"):
        svc.ArenaService(svc.ServiceConfig(**{**harness.service.config.__dict__, "object_store": BrokenObjects()})).startup_checks()


def test_admission_exempts_baseline_and_rejects_overflow_before_acceptance(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=["Zulu-1", "Zulu-2", "Zulu-3", "Zulu-4", "Zulu-5"], runners=["alpha"])
    harness.max_challengers = 2
    harness.service = harness.build_service()  # the cap is a round default, read when the service is built
    harness.chain.epoch = 29000
    service = harness.service
    configuration = service.create_round(datetime.now(timezone.utc) + timedelta(minutes=30), round_id="arena-2026-09-03-cap")
    assert configuration["max_challengers"] == 2
    harness.round_id = configuration["round_id"]
    round_id = harness.round_id
    submitted = [harness.submit(flavor, round_id) for flavor in harness.challengers[:2]]
    for flavor in harness.challengers[2:]:
        with pytest.raises(svc.ServiceError, match="submission_rejected:capacity.round_full"):
            harness.submit(flavor, round_id)
    harness.clock.advance_to(harness.schedule()["submission_cutoff"])
    committed = service.advance_round(round_id)
    assert committed["status"] == "ok"
    participants = service.store.get_round(round_id)["participants"]
    frozen_challengers = {p["submission_id"] for p in participants if not p["is_king"]}
    assert len(frozen_challengers) == 2
    assert sum(1 for participant in participants if participant["is_king"]) == 1
    by_id = {row["submission_id"]: row for row in service.store.list_submissions(round_id)}
    frozen = {submission_id for submission_id in submitted if by_id[submission_id]["status"] == "frozen"}
    assert frozen == {participant["submission_id"] for participant in participants} & set(submitted)
    assert len(frozen) == 2
    rejected = [row for row in by_id.values() if row["status"] == "rejected"]
    assert len(rejected) == 3
    assert all((row["status"], row["rejection_rule"]) == ("rejected", "capacity.round_full") for row in rejected)
    service.store.cancel_round(round_id, "operator_abort")


# ---------------------------------------------------------------------------
# Validator scoring: a dead validator's leases move on, and the whole
# validator path works over the HTTP API a real runner uses.
# ---------------------------------------------------------------------------


def _start_round(harness: Harness, *, day: int = 9, epoch: int = 30000) -> int:
    """Create the round, admit every challenger, and return the participant count.

    Every published round claims its own reward epoch (a unique constraint), so
    tests that publish in the same module database pin distinct chain epochs.
    """

    service = harness.service
    harness.chain.epoch = epoch
    # Begin between the replacement freeze and submission cutoff. The real
    # database clock and signed service clock must agree for fixture reviews.
    harness.clock.now = datetime.now(timezone.utc)
    cutoff = datetime.now(timezone.utc) + timedelta(minutes=30)
    configuration = service.create_round(cutoff, round_id="arena-2026-10-%02d" % day)
    harness.round_id = configuration["round_id"]
    for flavor in harness.challengers:
        harness.submit(flavor, harness.round_id)
    harness.clock.advance_to(harness.schedule()["submission_cutoff"])
    assert service.advance_round(harness.round_id)["status"] == "ok"
    for participant in service.store.get_round(harness.round_id)["participants"]:
        harness.flavors.setdefault(participant["submission_id"], "PublicBaseline")
    return len(service.store.get_round(harness.round_id)["participants"])


def test_fresh_completion_signature_keeps_the_same_result_idempotent(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    participants = _start_round(harness, day=24, epoch=31400)
    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert harness.service.advance_round(harness.round_id)["assignments"] == (
        contracts.STAGE_1_ICP_COUNT * participants
    )
    runner_key = keypair("svc-runner-alpha")
    claim_envelope = contracts.build_signed_request(
        scope=contracts.SCOPE_CLAIM,
        round_id=harness.round_id,
        hotkey=runner_key.ss58_address,
        body={"declared_parallelism": 1},
        timestamp=int(harness.clock().timestamp()),
        sign_message=lambda message: runner_key.sign(message.encode()).hex(),
    )
    lease = harness.service.handle_claim(claim_envelope)
    assert lease["status"] == "leased"
    icp = lease["icp"]
    output = rn.output_document_from_bytes(
        json.dumps(
            {
                "companies": [
                    {
                        "company_name": "Late Settlement Company",
                        "company_website": "https://late-settlement.example.com",
                        "company_linkedin": "",
                        "industry": icp["industry"],
                        "employee_count": icp["employee_count"][0],
                        "company_stage": str(icp.get("company_stage") or ""),
                        "country": icp.get("country") or "United States",
                        "state": "",
                        "fit_summary": "The company matches the ICP.",
                        "fit_evidence_urls": [
                            "https://late-settlement.example.com/about"
                        ],
                        "intent_signals": [
                            {
                                "description": "Raised a round",
                                "url": "https://late-settlement.example.com/news",
                                "date": "2026-08-01",
                                "why_now": "The funding makes outreach timely.",
                                "snippet": "Funding announced",
                                "matched_icp_signal": 0,
                            }
                        ],
                    }
                ]
            }
        ).encode()
    )
    body = {
        "run_id": lease["run_id"],
        "lease_token": lease["lease_token"],
        "result": {
            "schema_version": contracts.RUN_RESULT_SCHEMA_VERSION,
            "resource_summary": {
                "wall_seconds": 1.0,
                "cpu_seconds": 1.0,
                "max_rss_bytes": 1024,
                "stdout_bytes": 0,
                "stderr_bytes": 0,
                "provider_call_count": 0,
            },
            "started_at": "2026-10-24T01:00:00Z",
            "finished_at": "2026-10-24T01:00:01Z",
            "terminal_status": "accepted",
        },
        "output": output,
    }
    request_id = "b" * 32

    def complete():
        return harness.service.handle_complete(
            contracts.build_signed_request(
                scope=contracts.SCOPE_COMPLETE,
                round_id=harness.round_id,
                hotkey=runner_key.ss58_address,
                body=body,
                timestamp=int(harness.clock().timestamp()),
                request_id=request_id,
                sign_message=lambda message: runner_key.sign(message.encode()).hex(),
            )
        )

    first = complete()
    assert first["status"] == "accepted"
    stored_before = harness.service.store.get_run(lease["run_id"])
    object_before = harness.objects.get(stored_before["output_ref"])

    harness.clock.now += timedelta(seconds=280)
    replay = complete()

    assert replay["status"] == "accepted" and replay["idempotent"] is True
    stored_after = harness.service.store.get_run(lease["run_id"])
    assert stored_after["output_ref"] == stored_before["output_ref"]
    assert stored_after["result_doc"] == stored_before["result_doc"]
    assert harness.objects.get(stored_after["output_ref"]) == object_before
    assert len(
        list((harness.objects_root / "arena" / harness.round_id / "outputs").glob("*.json"))
    ) == 1


def test_repeated_stage_one_judge_failure_recovers_without_fabricated_zero(connect, tmp_path):
    harness = Harness(
        connect,
        tmp_path,
        challengers=["JudgeFailOne", "JudgePassOne"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=30, epoch=30100)
    failed = next(
        participant
        for participant in harness.service.store.get_round(harness.round_id)[
            "participants"
        ]
        if harness.flavors[participant["submission_id"]] == "JudgeFailOne"
    )
    harness.sandbox.judge_failures.add(("JudgeFailOne", 0))
    _run_stage_one_to_scoring(harness, participants, runners=2)
    harness.run_stage_with_runners(2)

    assert harness.service.advance_round(harness.round_id)["status"] == "waiting"
    _make_pending_judge_retries_ready(harness)
    harness.run_stage_with_runners(2)
    assert harness.service.advance_round(harness.round_id)["status"] == "waiting"
    assert all(run["per_icp_score"] is None for run in harness.service.store.list_runs(
        harness.round_id, stage=1, submission_id=failed["submission_id"], kind="execute"))
    harness.sandbox.judge_failures.remove(("JudgeFailOne", 0))
    _make_pending_judge_retries_ready(harness)
    harness.advance_until("published", runners=2)

    row = harness.service.store.get_round(harness.round_id)
    assert row["status"] == "published" and row["cancel_reason"] is None
    assert row["publication_doc"] is not None and row["finalists"]
    score_runs = harness.service.store.list_runs(
        harness.round_id,
        stage=1,
        submission_id=failed["submission_id"],
        kind="score",
    )
    failed_score_runs = [run for run in score_runs if run["status"] == "failed"]
    assert len(failed_score_runs) == 2
    assert {run["terminal_cause"] for run in failed_score_runs} == {"judge_error"}
    assert {int(run["attempt"]) for run in failed_score_runs} == {1, 2}
    assert {
        tuple(sorted(run["result_doc"]["failure_diagnostic"].items()))
        for run in failed_score_runs
    } == {
        (("error_class", "missing_output"), ("stage", "sandbox_output"))
    }
    assert all(
        set(run["result_doc"])
        == {
            "schema_version",
            "resource_summary",
            "started_at",
            "finished_at",
            "terminal_status",
            "failure_diagnostic",
        }
        for run in failed_score_runs
    )
    execute_runs = harness.service.store.list_runs(
        harness.round_id,
        stage=1,
        kind="execute",
    )
    affected = [
        run for run in execute_runs
        if run["submission_id"] == failed["submission_id"]
        and run["icp_position"] == 0
    ]
    assert len(affected) == 1 and affected[0]["per_icp_score"] > 0


def test_systemic_verifier_reason_survives_runner_completion_and_publication(
    connect, tmp_path, monkeypatch
):
    import os

    from lab_arena import quality_policy, scorer_entrypoint

    harness = Harness(
        connect,
        tmp_path,
        challengers=["BlockedReason", "BlockedReasonPass"],
        runners=["alpha"],
    )
    # The module database retains prior rounds; day 24 belongs to the late
    # completion test above and is already closed to new submissions.
    participants = _start_round(harness, day=25, epoch=30425)
    _run_stage_one_to_scoring(harness, participants, runners=1)
    original_run_icp = harness.sandbox.run_icp
    scorer_calls = 0

    def run_icp(spec, **kwargs):
        document = json.loads(
            (spec.input_dir / runtime.INPUT_FILE_NAME).read_text()
        )
        companies = list(document.get("companies") or [])
        blocked = (
            document.get("schema_version") == scoring.SCORING_INPUT_SCHEMA_VERSION
            and companies
            and str(companies[0].get("company_name") or "").startswith(
                "BlockedReason Company"
            )
            and int(str(document["icp"]["icp_id"]).rsplit("_", 1)[-1]) == 1
        )
        if not blocked:
            return original_run_icp(spec, **kwargs)

        def fixed_scorer(_policy, **_kwargs):
            def score(batch, icp, _is_reference_model):
                nonlocal scorer_calls
                scorer_calls += 1
                scored, _ = verify.bucket_skip(icp, batch)
                return [
                    {
                        "final_score": 0.0,
                        "failure_reason": "Company fit unavailable",
                        "intent_signals_detail": [],
                        "verifier_gate_receipts": [
                            {
                                "gate": "company_fit",
                                "decision": "unavailable",
                                "failure_reason_code": "provider_error",
                            }
                        ],
                    }
                    for _ in scored
                ]

            return score

        saved_environment = dict(os.environ)
        try:
            with monkeypatch.context() as patch:
                # Each production judge starts in a fresh process. Earlier
                # unit tests may leave inert provider keys in this process.
                for name in scoring.CREDENTIAL_ENV_NAMES:
                    patch.delenv(name, raising=False)
                patch.setattr(scoring, "lab_scorer", fixed_scorer)
                patch.setattr(quality_policy, "scorer_enabled", lambda _policy: False)
                output = scorer_entrypoint.score_input(document)
        finally:
            os.environ.clear()
            os.environ.update(saved_environment)
        assert output["reason"] == "provider_error"
        return runtime.fake_result(
            exit_code=0,
            output_bytes=json.dumps(output).encode(),
        )

    monkeypatch.setattr(harness.sandbox, "run_icp", run_icp)
    build_runner = harness.runner
    monkeypatch.setattr(
        harness,
        "runner",
        lambda index, parallel=4: build_runner(index, parallel=1),
    )
    harness.run_stage_with_runners(1)
    assert harness.service.advance_round(harness.round_id)["status"] == "waiting"
    _make_pending_judge_retries_ready(harness)
    harness.run_stage_with_runners(1)
    closed = harness.service.advance_round(harness.round_id)
    assert closed["status"] == "waiting" and closed["round_status"] == "stage1_scoring"
    round_row = harness.service.store.get_round(harness.round_id)
    assert round_row["status"] == "stage1_scoring"
    failed_runs = [
        run
        for run in harness.service.store.list_runs(
            harness.round_id, stage=1, kind="score"
        )
        if run["status"] == "failed"
        and run["result_doc"].get("failure_diagnostic", {}).get("reason")
        == "provider_error"
    ]
    assert len(failed_runs) == contracts.MAX_ATTEMPTS_PER_ASSIGNMENT
    assert scorer_calls == (
        contracts.MAX_ATTEMPTS_PER_ASSIGNMENT * scoring.MAX_JUDGE_RETRIES
    )
    reopened_store = harness.make_store()
    try:
        reloaded = [reopened_store.get_run(run["run_id"]) for run in failed_runs]
    finally:
        reopened_store.close()
    assert {
        run["result_doc"]["failure_diagnostic"]["reason"] for run in reloaded
    } == {"provider_error"}
    monkeypatch.setattr(harness.sandbox, "run_icp", original_run_icp)
    _make_pending_judge_retries_ready(harness)
    harness.advance_until("published", runners=1)
    published = harness.service.store.get_round(harness.round_id)
    assert published["status"] == "published"
    assert published["publication_doc"] is not None


def test_admission_budget_failure_completes_over_http_and_retries(
    connect, tmp_path, monkeypatch
):
    """A scorer's fixed reason crosses runner, HTTP, and store; a bad one cannot."""

    from fastapi.testclient import TestClient

    from lab_arena.api import create_app

    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    participants = _start_round(harness, day=28, epoch=33428)
    _run_stage_one_to_scoring(harness, participants, runners=1)

    original_run_icp = harness.sandbox.run_icp
    injected = False

    def one_interrupted_score(spec, **kwargs):
        nonlocal injected
        document = json.loads((spec.input_dir / runtime.INPUT_FILE_NAME).read_text())
        if (
            not injected
            and document.get("schema_version") == scoring.SCORING_INPUT_SCHEMA_VERSION
        ):
            injected = True
            failure = scoring.build_scoring_failure(
                document["scored_run_id"], "judge_error",
                reason="admission_budget_interrupted",
            )
            return runtime.fake_result(
                exit_code=0, output_bytes=json.dumps(failure).encode("utf-8")
            )
        return original_run_icp(spec, **kwargs)

    monkeypatch.setattr(harness.sandbox, "run_icp", one_interrupted_score)
    with TestClient(create_app(harness.service)) as client:
        original_post = client.post
        observed = {}
        runner_key = keypair("svc-runner-alpha")

        def checked_post(url, *args, **kwargs):
            if str(url).endswith("/complete"):
                envelope = json.loads(kwargs["content"])
                body = envelope["body"]
                result = body["result"]
                diagnostic = result.get("failure_diagnostic") or {}
                if diagnostic.get("reason") == "admission_budget_interrupted":
                    run_id = body["run_id"]
                    assert harness.service.store.get_run(run_id)["status"] == "leased"
                    bad_result = {
                        **result,
                        "failure_diagnostic": {**diagnostic, "reason": "unknown_new_reason"},
                    }
                    bad = contracts.build_signed_request(
                        scope=contracts.SCOPE_COMPLETE,
                        round_id=harness.round_id,
                        hotkey=runner_key.ss58_address,
                        body={**body, "result": bad_result},
                        timestamp=int(harness.clock().timestamp()),
                        sign_message=lambda message: runner_key.sign(message.encode()).hex(),
                    )
                    rejected = original_post(
                        url, content=contracts.canonical_json(bad).encode("utf-8"),
                        headers={"content-type": "application/json"},
                    )
                    assert rejected.status_code == 400
                    assert rejected.json()["code"].startswith("run_result_invalid:")
                    assert harness.service.store.get_run(run_id)["status"] == "leased"
                    observed["failed_run_id"] = run_id
                response = original_post(url, *args, **kwargs)
                if diagnostic.get("reason") == "admission_budget_interrupted":
                    assert response.status_code == 200
                return response
            return original_post(url, *args, **kwargs)

        client.post = checked_post
        harness.api_factory = lambda: rn.HttpArenaApiClient("http://localhost", client=client)
        build_runner = harness.runner
        monkeypatch.setattr(
            harness, "runner", lambda index, parallel=4: build_runner(index, parallel=1)
        )
        harness.run_stage_with_runners(1)

        assert injected and observed.get("failed_run_id")
        failed = harness.service.store.get_run(observed["failed_run_id"])
        assert failed["status"] == "failed" and failed["terminal_cause"] == "judge_error"
        assert failed["result_doc"]["failure_diagnostic"] == {
            "stage": "scorer",
            "error_class": "judge_error",
            "reason": "admission_budget_interrupted",
        }
        retries = [
            run for run in harness.service.store.list_runs(
                harness.round_id, stage=1, kind="score"
            )
            if run["assignment_id"] == failed["assignment_id"]
            and run["attempt"] == 2
        ]
        assert len(retries) == 1
        assert retries[0]["status"] == "pending"
        assert retries[0]["output_ref"] is None
        _make_pending_judge_retries_ready(harness)
        harness.run_stage_with_runners(1)
        retries[0] = harness.service.store.get_run(retries[0]["run_id"])
        assert retries[0]["status"] == "accepted"
        assert retries[0]["scored_run_id"] == failed["scored_run_id"]
        assert retries[0]["output_ref"]


def test_exhausted_company_evidence_continues_remaining_companies_and_round(
    connect, tmp_path, monkeypatch
):
    """A source wall costs one company credit, not the other jobs or publication."""
    import os
    from collections import Counter

    from lab_arena import quality_policy, scorer_entrypoint
    from qualification.scoring.competition import count_penalizable_false_positives

    harness = Harness(
        connect, tmp_path,
        challengers=["LocalFailure", "LocalPass"], runners=["alpha"],
    )
    participants = _start_round(harness, day=27, epoch=33427)
    _run_stage_one_to_scoring(harness, participants, runners=1)
    original_run_icp = harness.sandbox.run_icp
    calls = Counter()
    accepted_breakdowns = []

    def run_icp(spec, **kwargs):
        document = json.loads((spec.input_dir / runtime.INPUT_FILE_NAME).read_text())
        companies = document.get("companies") or []
        if not (
            document.get("schema_version") == scoring.SCORING_INPUT_SCHEMA_VERSION
            and companies
            and companies[0]["company_name"].startswith("LocalFailure Company")
            and document["icp"]["icp_id"].endswith("_001")
        ):
            return original_run_icp(spec, **kwargs)

        def local_scorer(_policy, **_kwargs):
            def score(batch, icp, reference):
                rows = deterministic_scorer(batch, icp, reference)
                scored, _ = verify.bucket_skip(icp, batch)
                for row, index in zip(rows, scored):
                    name = batch[index]["company_name"]
                    calls[name] += 1
                    if name == "LocalFailure Company 0":
                        row.update(
                            final_score=0.0,
                            failure_reason="Company fit unavailable",
                            verifier_gate_receipts=[{
                                "gate": "company_fit",
                                "decision": "unavailable",
                                "failure_class": "employee_size_verification_failed",
                                "failure_reason_code": "source_blocked",
                            }],
                        )
                return rows
            return score

        saved_environment = dict(os.environ)
        try:
            with monkeypatch.context() as patch:
                # Each production judge starts in a fresh process. Earlier
                # unit tests may leave inert provider keys in this process.
                for name in scoring.CREDENTIAL_ENV_NAMES:
                    patch.delenv(name, raising=False)
                patch.setattr(scoring, "lab_scorer", local_scorer)
                patch.setattr(quality_policy, "scorer_enabled", lambda _policy: False)
                output = scorer_entrypoint.score_input(document)
        finally:
            os.environ.clear()
            os.environ.update(saved_environment)
        assert "failure" not in output
        accepted_breakdowns.extend(output["breakdowns"])
        return runtime.fake_result(exit_code=0, output_bytes=json.dumps(output).encode())

    monkeypatch.setattr(harness.sandbox, "run_icp", run_icp)
    build_runner = harness.runner
    monkeypatch.setattr(harness, "runner", lambda index, parallel=4: build_runner(index, parallel=1))
    harness.advance_until("stage1_scored", runners=1)
    assert calls["LocalFailure Company 0"] == scoring.MAX_JUDGE_RETRIES
    assert all(calls[f"LocalFailure Company {index}"] == 1 for index in range(1, 5))
    assert len(accepted_breakdowns) == 5
    assert accepted_breakdowns[0]["final_score"] == 0.0
    assert all(row["final_score"] > 0 for row in accepted_breakdowns[1:])
    assert count_penalizable_false_positives(
        accepted_breakdowns[:1], icp_has_intent_signals=True,
    ) == (0, 0)

    # Resume using a new service/store instance, as a gateway restart would.
    harness.service = harness.build_service()
    harness.advance_until("published", runners=1)
    fresh_store = harness.make_store()
    try:
        row = fresh_store.get_round(harness.round_id)
        executions = fresh_store.list_runs(harness.round_id, kind="execute")
        judges = fresh_store.list_runs(harness.round_id, kind="score")
    finally:
        fresh_store.close()
    assert row["status"] == "published" and row["cancel_reason"] is None
    assert row["publication_doc"] is not None
    assert len(row["publication_doc"]["final_ranking"]) == participants
    assert len(executions) == participants * 20
    assert all(run["per_icp_score"] is not None for run in executions)
    assert all(run["status"] == "accepted" for run in judges)
    assert all(run["attempt"] == 1 for run in judges)
    failure_submission = next(
        sub_id for sub_id, flavor in harness.flavors.items() if flavor == "LocalFailure"
    )
    affected = next(
        run for run in executions
        if run["submission_id"] == failure_submission and run["icp_position"] == 0
    )
    assert affected["per_icp_score"] > 0  # Four valid companies still contribute.
    public = harness.service.public_results(harness.round_id, failure_submission)
    assert public
    assert_canary_absent(harness, connect)


def test_failed_judgment_stays_unscored_until_valid_continuation(
    connect, tmp_path
):
    harness = Harness(
        connect,
        tmp_path,
        challengers=["EarlyCancelFail", "EarlyCancelVisible"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=23, epoch=30423)
    _run_stage_one_to_scoring(harness, participants, runners=2)
    assert len(harness.service.public_benchmark(harness.round_id)["icps"]) == 20
    expected_icps = harness.service.benchmark_icps(harness.round_id)
    store = harness.service.store
    round_participants = store.get_round(harness.round_id)["participants"]
    failing = next(
        participant
        for participant in round_participants
        if harness.flavors[participant["submission_id"]] == "EarlyCancelFail"
    )
    visible = next(
        participant
        for participant in round_participants
        if harness.flavors[participant["submission_id"]] == "EarlyCancelVisible"
    )

    def claim_for(participant, runner_index):
        token = new_lease_token()
        request_id = contracts.new_request_id()
        result = store.claim_assignment(
            round_id=harness.round_id,
            runner_hotkey=harness.runner_keys[runner_index],
            declared_parallelism=1,
            slot_ceiling=1,
            excluded_miner_hotkeys=[harness.runner_keys[runner_index], *[
                row["miner_hotkey"]
                for row in round_participants
                if row["submission_id"] != participant["submission_id"]
            ]],
            request_id=request_id,
            request_hash=contracts.document_hash({"request_id": request_id}),
            lease_token_hash=hash_lease_token(token),
        )
        assert result["status"] == "leased", result
        return result, token

    accepted, accepted_token = claim_for(visible, 0)
    accepted_ref = "arena/%s/outputs/%s.json" % (
        harness.round_id,
        accepted["run_id"],
    )
    scored_execution = store.get_run(accepted["scored_run_id"])
    companies = json.loads(
        harness.objects.get(scored_execution["output_ref"]).decode("utf-8")
    )["companies"]
    assert companies
    icp = harness.service.benchmark_icps(harness.round_id)[
        int(accepted["icp_position"])
    ]
    harness.objects.put(
        accepted_ref,
        json.dumps(
            scoring.build_scoring_output(
                accepted["scored_run_id"],
                deterministic_scorer(companies, icp, False),
            )
        ).encode("utf-8"),
    )
    runner_key = keypair("svc-runner-alpha")
    accepted_output = json.loads(harness.objects.get(accepted_ref))
    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    completion = contracts.build_signed_request(
        scope=contracts.SCOPE_COMPLETE, round_id=harness.round_id,
        hotkey=runner_key.ss58_address,
        body={"run_id": accepted["run_id"], "lease_token": accepted_token,
              "result": {"schema_version": contracts.RUN_RESULT_SCHEMA_VERSION,
                         "terminal_status": "accepted", "started_at": timestamp,
                         "finished_at": timestamp, "resource_summary": {
                             "wall_seconds": 0.0, "cpu_seconds": 0.0,
                             "max_rss_bytes": 0, "stdout_bytes": 0,
                             "stderr_bytes": 0, "provider_call_count": 0}},
              "output": accepted_output},
        timestamp=int(harness.clock().timestamp()),
        sign_message=lambda message: runner_key.sign(message.encode()).hex(),
    )
    assert harness.service.handle_complete(completion)["status"] == "accepted"
    accepted_ref = store.get_run(accepted["run_id"])["output_ref"]
    assert store.get_judgment_cache(store.get_run(accepted["run_id"])["judgment_cache_key"]) is not None

    first, first_token = claim_for(failing, 0)
    first_failure = store.complete_attempt(
        run_id=first["run_id"],
        lease_token_hash=hash_lease_token(first_token),
        result={"terminal_status": "judge_error"},
        terminal_cause="judge_error",
        output_ref="",
    )
    assert first_failure["confirmation_attempt"] == 2
    assert harness.service.advance_round(harness.round_id) == {
        "status": "waiting",
        "round_status": "stage1_scoring",
    }

    _make_pending_judge_retries_ready(harness)
    second, second_token = claim_for(failing, 1)
    assert second["assignment_id"] == first["assignment_id"]
    assert int(second["attempt"]) == contracts.MAX_ATTEMPTS_PER_ASSIGNMENT
    decisive_failure_result = {
        "terminal_status": "judge_error",
        "failure_diagnostic": {
            "stage": "scorer",
            "error_class": "judge_error",
            "reason": "source_blocked",
        },
    }
    assert store.complete_attempt(
        run_id=second["run_id"],
        lease_token_hash=hash_lease_token(second_token),
        result=decisive_failure_result,
        terminal_cause="judge_error",
        output_ref="",
    )["status"] == "failed"
    assert store.list_runs(
        harness.round_id, stage=1, status="pending", kind="score"
    )

    waiting = harness.service.advance_round(harness.round_id)
    assert waiting == {
        "status": "waiting",
        "round_status": "stage1_scoring",
    }
    row = store.get_round(harness.round_id)
    assert row["status"] == "stage1_scoring"
    assert store.list_runs(harness.round_id, stage=1, status="pending")

    assert store.get_run(first["scored_run_id"])["per_icp_score"] is None
    _make_pending_judge_retries_ready(harness)
    harness.run_stage_with_runners(2)
    harness.advance_until("stage1_scored", runners=2)
    row = store.get_round(harness.round_id)
    assert row["status"] == "stage1_scored"
    assert row["cancel_reason"] is None
    post_close_token = new_lease_token()
    post_close_request_id = contracts.new_request_id()
    post_close = store.claim_assignment(
        round_id=harness.round_id,
        runner_hotkey=harness.runner_keys[0],
        declared_parallelism=1,
        slot_ceiling=1,
        excluded_miner_hotkeys=[],
        request_id=post_close_request_id,
        request_hash=contracts.document_hash({"request_id": post_close_request_id}),
        lease_token_hash=hash_lease_token(post_close_token),
    )
    # Current continuation remains claimable across phase closure, but every
    # accepted assignment is final and no further work is available.
    assert post_close == {"status": "no_pending"}

    reopened_store = harness.make_store()
    try:
        persisted_failure = reopened_store.get_run(second["run_id"])
    finally:
        reopened_store.close()
    assert persisted_failure["status"] == "failed"
    assert persisted_failure["result_doc"] == decisive_failure_result

    accepted_after = store.get_run(accepted["run_id"])
    assert accepted_after["status"] == "accepted"
    assert accepted_after["output_ref"] == accepted_ref
    assert len(harness.service.public_benchmark(harness.round_id)["icps"]) == 20
    assert harness.service.benchmark_icps(harness.round_id) == expected_icps
    execution_runs = store.list_runs(
        harness.round_id, stage=1, kind="execute"
    )
    assert len(execution_runs) == contracts.STAGE_1_ICP_COUNT * participants
    assert all(run["status"] == "accepted" for run in execution_runs)
    affected = [
        run for run in execution_runs
        if run["submission_id"] == failing["submission_id"]
        and run["icp_position"] == int(first["icp_position"])
    ]
    assert len(affected) == 1 and affected[0]["per_icp_score"] > 0
    assert store.get_run(accepted["scored_run_id"])["per_icp_score"] is not None
    assert all(
        run["per_icp_score"] is not None
        for run in execution_runs
        if run["submission_id"] == visible["submission_id"]
    )


@pytest.mark.parametrize(
    ("malformation", "day"),
    (
        ("invalid_json", 18),
        ("wrong_run_id", 19),
        ("invalid_breakdowns", 20),
        ("failure_document", 21),
    ),
)
def test_malformed_accepted_scoring_artifact_cancels_without_partial_scores(
    connect, tmp_path, monkeypatch, malformation, day
):
    harness = Harness(
        connect,
        tmp_path,
        challengers=["MalformedJudgeArtifact"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=day, epoch=30400 + day)
    challenger_id = next(
        participant["submission_id"]
        for participant in harness.service.store.get_round(harness.round_id)[
            "participants"
        ]
        if not participant["is_king"]
    )
    _run_stage_one_to_scoring(harness, participants, runners=2)
    harness.run_stage_with_runners(2)
    closed = harness.service.advance_round(harness.round_id)
    score_run = next(
        run
        for run in harness.service.store.list_runs(
            harness.round_id,
            stage=1,
            submission_id=challenger_id,
            kind="score",
        )
        if run["status"] == "accepted"
    )
    original_get = harness.objects.get
    document = json.loads(original_get(score_run["output_ref"]).decode("utf-8"))
    if malformation == "invalid_json":
        malformed = b"{"
    elif malformation == "wrong_run_id":
        document["scored_run_id"] = "another-run"
        malformed = json.dumps(document).encode("utf-8")
    elif malformation == "invalid_breakdowns":
        document["breakdowns"] = []
        malformed = json.dumps(document).encode("utf-8")
    else:
        malformed = json.dumps(
            scoring.build_scoring_failure(
                score_run["scored_run_id"], "judge_error", "late failure"
            )
        ).encode("utf-8")

    def get(ref):
        return malformed if ref == score_run["output_ref"] else original_get(ref)

    monkeypatch.setattr(harness.objects, "get", get)
    # Integrity rounds read the accepted immutable cache, not the raw score
    # artifact. Corrupt the selected evidence at the read seam as well; stored
    # evidence and its original hash remain unchanged.
    original_cache = harness.service.store.get_judgment_cache
    cache_key = score_run["judgment_cache_key"]
    assert cache_key
    valid_cache = original_cache(cache_key)

    def cache(key):
        value = original_cache(key)
        if key != cache_key:
            return value
        value = json.loads(json.dumps(value, default=str))
        evidence = value["evidence_doc"]
        if malformation == "invalid_json":
            value["evidence_doc"] = "{"
        elif malformation == "wrong_run_id":
            evidence["source_scored_run_id"] = "another-run"
        elif malformation == "invalid_breakdowns":
            evidence["breakdowns"] = []
        else:
            evidence["breakdowns"] = {"failure": "judge_error"}
        return value

    monkeypatch.setattr(harness.service.store, "get_judgment_cache", cache)
    cancelled = harness.service.advance_round(harness.round_id)

    row = harness.service.store.get_round(harness.round_id)
    assert closed["status"] == "closed" and closed["round_status"] == "stage1_judged"
    assert cancelled["status"] == "cancelled" and row["status"] == "cancelled"
    assert row["cancel_reason"] == svc.CANCEL_REASONS["scoring_incomplete"]
    assert row["publication_doc"] is None and not row["finalists"]
    execute_runs = harness.service.store.list_runs(
        harness.round_id, stage=1, kind="execute"
    )
    assert all(run["per_icp_score"] is None for run in execute_runs)
    assert original_cache(cache_key) == valid_cache


def test_missing_scoring_result_reports_incomplete_without_partial_scores(
    connect, tmp_path, monkeypatch
):
    harness = Harness(
        connect,
        tmp_path,
        challengers=["MissingJudgeResult"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=22, epoch=30422)
    _run_stage_one_to_scoring(harness, participants, runners=2)
    harness.run_stage_with_runners(2)
    closed = harness.service.advance_round(harness.round_id)
    participants_before = list(
        harness.service.store.get_round(harness.round_id)["participants"]
    )
    scoring_outputs = harness.service._scoring_outputs(harness.round_id, 1)
    missing_run_id = next(iter(scoring_outputs))
    monkeypatch.setattr(
        harness.service,
        "_scoring_outputs",
        lambda round_id, stage, **_kwargs: {
            run_id: run
            for run_id, run in scoring_outputs.items()
            if run_id != missing_run_id
        },
    )

    waiting = harness.service.advance_round(harness.round_id)
    assert waiting == {"status": "retry", "round_status": "stage1_judged",
                       "reason": "judge_incomplete", "remaining": 1}
    assert all(run["per_icp_score"] is None for run in
               harness.service.store.list_runs(harness.round_id, stage=1, kind="execute"))
    harness.clock.advance_to(harness.schedule()["publication_deadline"])
    cancelled = harness.service.advance_round(harness.round_id)

    row = harness.service.store.get_round(harness.round_id)
    assert closed["status"] == "closed" and closed["round_status"] == "stage1_judged"
    assert cancelled["status"] == "cancelled" and row["status"] == "cancelled"
    assert row["cancel_reason"] == svc.CANCEL_REASONS["scoring_incomplete"]
    assert row["participants"] == participants_before and not row["finalists"]
    execute_runs = harness.service.store.list_runs(
        harness.round_id, stage=1, kind="execute"
    )
    assert all(run["per_icp_score"] is None for run in execute_runs)


def test_repeated_final_judge_failure_recovers_without_fabricated_zero(connect, tmp_path):
    harness = Harness(
        connect,
        tmp_path,
        challengers=["JudgeFailFinal", "JudgePassFinal"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=11, epoch=30200)
    _run_stage_one_to_scoring(harness, participants, runners=2)
    harness.advance_until("stage1_scored", runners=2)
    failed = next(
        participant
        for participant in harness.service.store.get_round(harness.round_id)[
            "participants"
        ]
        if harness.flavors[participant["submission_id"]] == "JudgeFailFinal"
    )
    assert failed["submission_id"] in harness.service.store.get_round(
        harness.round_id
    )["finalists"]
    finalists_before = list(
        harness.service.store.get_round(harness.round_id)["finalists"]
    )
    harness.sandbox.judge_failures.add(("JudgeFailFinal", 10))
    harness.advance_until("stage2_scoring", runners=2)
    harness.run_stage_with_runners(2)
    final_scoring_close = datetime.strptime(
        harness.schedule()["final_scoring_close"], "%Y-%m-%dT%H:%M:%SZ"
    ).replace(tzinfo=timezone.utc)
    assert harness.clock.now < final_scoring_close

    assert harness.service.advance_round(harness.round_id)["status"] == "waiting"
    _make_pending_judge_retries_ready(harness)
    harness.run_stage_with_runners(2)
    assert harness.service.advance_round(harness.round_id)["status"] == "waiting"
    harness.sandbox.judge_failures.remove(("JudgeFailFinal", 10))
    _make_pending_judge_retries_ready(harness)
    harness.advance_until("published", runners=2)

    row = harness.service.store.get_round(harness.round_id)
    assert row["status"] == "published" and row["cancel_reason"] is None
    assert row["finalists"] == finalists_before
    assert row["publication_doc"] is not None
    execute_runs = harness.service.store.list_runs(
        harness.round_id,
        stage=2,
        submission_id=failed["submission_id"],
        kind="execute",
    )
    assert len(execute_runs) == 10
    affected = [run for run in execute_runs if run["icp_position"] == 10]
    assert len(affected) == 1 and affected[0]["per_icp_score"] > 0
    assert all(
        run["per_icp_score"] is not None
        for run in execute_runs
        if run["icp_position"] != 10
    )


def test_miner_credential_failure_keeps_uncertain_bills_and_no_fabricated_zero(
    connect, tmp_path, monkeypatch
):
    harness = Harness(
        connect,
        tmp_path,
        challengers=["CredentialFail", "CredentialPass"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=15, epoch=30275)
    failed = next(
        participant
        for participant in harness.service.store.get_round(harness.round_id)[
            "participants"
        ]
        if harness.flavors[participant["submission_id"]] == "CredentialFail"
    )
    _run_stage_one_to_scoring(harness, participants, runners=2)
    credentials = harness.service.config.credential_manager
    original_runtime_key = credentials.runtime_key

    def runtime_key(row, provider):
        if row["submission_id"] == failed["submission_id"]:
            return "miner-refused"
        return original_runtime_key(row, provider)

    monkeypatch.setattr(credentials, "runtime_key", runtime_key)
    harness.run_stage_with_runners(2)
    assert harness.service.advance_round(harness.round_id)["status"] == "waiting"
    failures = [run for run in harness.service.store.list_runs(
        harness.round_id, stage=1, submission_id=failed["submission_id"], kind="score")
        if run["status"] == "failed"]
    assert failures and {run["terminal_cause"] for run in failures} == {"credential_error"}
    assert {run["attempt"] for run in failures} == {1}
    monkeypatch.setattr(credentials, "runtime_key", original_runtime_key)
    _make_pending_judge_retries_ready(harness)
    harness.run_stage_with_runners(2)
    assert harness.service.advance_round(harness.round_id)["status"] == "waiting"
    # Restoring a fixture key cannot erase the first dispatched call's unknown
    # bill. The real reservation/budget gates keep retries unmeasured.
    ledger = harness.service.store.list_ledger(submission_id=failed["submission_id"])
    assert any(entry["entry_kind"] == "uncertain" for entry in ledger)
    assert not [run for run in harness.service.store.list_runs(
        harness.round_id, stage=1, submission_id=failed["submission_id"], kind="score")
        if run["status"] == "accepted"]
    harness.clock.advance_to(harness.schedule()["publication_deadline"])
    closed = harness.service.advance_round(harness.round_id)
    assert closed["status"] == "closed" and closed["round_status"] == "stage1_judged"
    assert harness.service.advance_round(harness.round_id)["status"] == "cancelled"
    row = harness.service.store.get_round(harness.round_id)
    assert row["cancel_reason"] == svc.CANCEL_REASONS["scoring_incomplete"]
    assert row["publication_doc"] is None
    assert failed["submission_id"] in {p["submission_id"] for p in row["participants"]}
    execute_runs = harness.service.store.list_runs(
        harness.round_id, stage=1, submission_id=failed["submission_id"], kind="execute")
    assert len(execute_runs) == 10 and all(run["status"] == "accepted" for run in execute_runs)
    assert all(run["per_icp_score"] is None for run in execute_runs)
    assert harness.service.store.list_ledger(submission_id=failed["submission_id"]) == ledger
    assert all(harness.service.store.get_run(run["run_id"])["result_doc"] == run["result_doc"]
               for run in failures)

def test_baseline_judge_failure_requires_a_valid_retry_before_publication(connect, tmp_path):
    harness = Harness(
        connect,
        tmp_path,
        challengers=["JudgePassAgainstBaseline"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=14, epoch=30250)
    harness.sandbox.judge_failures.add(("PublicBaseline", 0))
    _run_stage_one_to_scoring(harness, participants, runners=2)
    harness.run_stage_with_runners(2)

    closed = harness.service.advance_round(harness.round_id)

    assert closed["status"] == "waiting" and closed["round_status"] == "stage1_scoring"
    assert harness.service.store.get_round(harness.round_id)["publication_doc"] is None
    harness.sandbox.judge_failures.remove(("PublicBaseline", 0))
    _make_pending_judge_retries_ready(harness)
    harness.advance_until("published", runners=2)
    assert harness.status() == "published"
    baseline_id = next(
        participant["submission_id"]
        for participant in harness.service.store.get_round(harness.round_id)["participants"]
        if participant["is_king"]
    )
    affected = [
        run for run in harness.service.store.list_runs(
            harness.round_id, stage=1, submission_id=baseline_id, kind="execute"
        )
        if run["icp_position"] == 0
    ]
    assert len(affected) == 1 and affected[0]["per_icp_score"] > 0


def test_a_prior_miner_winner_submits_fresh_source_as_a_challenger(isolated_lifecycle_connect, tmp_path):
    """A prior winner can submit fresh source beside its promoted baseline source."""

    connect = isolated_lifecycle_connect
    harness = Harness(connect, tmp_path, challengers=["Regal", "Rival"], runners=["alpha"])
    service = harness.service
    participants = _start_round(harness, day=16, epoch=30020)
    _run_stage_one_to_scoring(harness, participants, runners=1)
    harness.advance_until("published", runners=1)
    first = service.store.get_round(harness.round_id)
    king_hotkey = first["king_hotkey"]
    assert first["king_outcome"] == "crowned" and king_hotkey
    king_label = next(flavor for flavor in ("Regal", "Rival") if keypair("svc-miner-" + flavor).ss58_address == king_hotkey)
    repository_root = tmp_path / "fresh-promotion-repository"
    repository_root.mkdir()
    remote = promotion_repository(repository_root)
    service._config.baseline_promoter_factory = lambda: GitPromoter(
        str(remote), tmp_path / "fresh-promotion-objects"
    )

    def promoted_baseline(_url, _limit):
        return subprocess.run(
            ("git", "--git-dir", str(remote), "archive", "--format=tar.gz", "lab"),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout

    service._config.baseline_source_fetcher = promoted_baseline
    harness.clock.now = datetime.fromisoformat(
        str(first["published_at"]).replace("Z", "+00:00")
    )
    assert service.promote_pending_baselines() == {"status": "ok", "promoted": 1}
    # Next day: the prior winner submits fresh source under the same hotkey.
    harness.chain.epoch = 30040
    harness.clock.now = datetime.now(timezone.utc)
    configuration = service.create_round(
        datetime.now(timezone.utc) + timedelta(minutes=30),
        round_id="arena-2026-10-17-fresh",
    )
    harness.round_id = configuration["round_id"]
    fresh = harness.submit(king_label + "-Fresh", harness.round_id, miner_label=king_label)
    harness.submit("Rival" if king_label == "Regal" else "Regal", harness.round_id)
    harness.clock.advance_to(harness.schedule()["submission_cutoff"])
    assert service.advance_round(harness.round_id)["status"] == "ok" and harness.status() == "committed"
    parts = service.store.get_round(harness.round_id)["participants"]
    prior_winner_parts = [p for p in parts if p["miner_hotkey"] == king_hotkey]
    baseline_parts = [p for p in parts if p["is_king"]]
    fresh_row = service.store.get_submission(fresh)
    assert len(parts) == 3 and len(prior_winner_parts) == 1 and len(baseline_parts) == 1
    assert prior_winner_parts[0]["submission_id"] == fresh
    assert prior_winner_parts[0]["is_king"] is False
    assert prior_winner_parts[0]["submission_id"] == fresh_row["submission_id"]
    assert baseline_parts[0]["miner_hotkey"] == harness.baseline_hotkey
    assert fresh_row["status"] == "frozen" and fresh_row["is_king"] is False
    baseline_row = service.store.get_submission(baseline_parts[0]["submission_id"])
    with tarfile.open(
        fileobj=io.BytesIO(harness.objects.get(baseline_row["source_ref"])), mode="r:gz"
    ) as archive:
        assert archive.extractfile("flavor.txt").read().decode("utf-8") == king_label
    _run_stage_one_to_scoring(harness, 3, runners=1)
    harness.advance_until("published", runners=1)
    second = service.store.get_round(harness.round_id)
    assert second["king_outcome"] in ("crowned", "no_king")
    assert_canary_absent(harness, connect)


def _run_stage_one_to_scoring(harness: Harness, participants: int, *, runners: int) -> None:
    service = harness.service
    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert service.advance_round(harness.round_id)["assignments"] == contracts.STAGE_1_ICP_COUNT * participants
    harness.run_stage_with_runners(runners)
    assert service.advance_round(harness.round_id)["status"] == "ok" and harness.status() == "stage1_closed"
    assert service.advance_round(harness.round_id)["assignments"] == contracts.STAGE_1_ICP_COUNT * participants and harness.status() == "stage1_scoring"


def test_a_validator_that_dies_mid_scoring_loses_its_lease_and_another_validator_finishes(isolated_lifecycle_connect, tmp_path):
    """Scoring leases expire like execution leases; the second attempt is any validator's."""


    connect = isolated_lifecycle_connect
    harness = Harness(connect, tmp_path, challengers=["Crash-A"], runners=["alpha", "beta"])
    service = harness.service
    participants = _start_round(harness, day=12, epoch=30300)
    round_id = harness.round_id
    _run_stage_one_to_scoring(harness, participants, runners=2)
    expected_abandoned = participants

    class DyingApi(InProcessApi):
        """The validator process dies after judging once for each submission."""

        dead_runs: set = set()

        def complete(self, envelope):
            body = envelope["body"]
            scoring_result = (body.get("output") or {}).get("schema_version") == "leadpoet.lab_arena.scoring_output.v1"
            if scoring_result and (
                body["run_id"] in DyingApi.dead_runs
                or len(DyingApi.dead_runs) < expected_abandoned
            ):
                DyingApi.dead_runs.add(body["run_id"])
                raise RuntimeError("validator died before completing")
            return super().complete(envelope)

    harness.api_factory = lambda: DyingApi(harness.service)
    dying = harness.runner(0)
    dying.run_once()  # claims up to four scoring leases; one per submission is lost
    dying.close()
    harness.api_factory = None
    assert dying.abandoned == expected_abandoned
    score_runs = service.store.list_runs(round_id, stage=1, kind="score")
    open_runs = [run for run in score_runs if run["status"] not in ("pending", "accepted", "failed")]
    assert len(open_runs) == expected_abandoned and all(run["runner_hotkey"] == harness.runner_keys[0] for run in open_runs), sorted((run["run_id"][-14:], run["status"], run["terminal_cause"], run["runner_hotkey"] == harness.runner_keys[0]) for run in score_runs)
    # Leases expire on the database clock: age the dead validator's leases past their TTL.
    with connect() as connection:
        with connection.cursor() as cursor:
            cursor.execute("UPDATE public.lab_arena_runs SET lease_expires_at = pg_catalog.clock_timestamp() - interval '1 minute' WHERE run_id = ANY(%s)", ([run["run_id"] for run in open_runs],))
        connection.commit()
    service.advance_round(round_id)  # the scoring window expires the leases and stays open
    assert harness.status() == "stage1_scoring"
    runs = service.store.list_runs(round_id, stage=1, kind="score")
    expired = [run for run in runs if run["terminal_cause"] == "lease_expired"]
    retries = [run for run in runs if run["status"] == "pending" and run["attempt"] == 2]
    assert len(expired) == expected_abandoned and len(retries) == expected_abandoned and {run["assignment_id"] for run in retries} == {run["assignment_id"] for run in expired}
    _make_pending_judge_retries_ready(harness)
    harness.advance_until("scored", runners=2)
    accepted = [run for run in service.store.list_runs(round_id, stage=1, kind="score") if run["status"] == "accepted"]
    assert len(accepted) == contracts.STAGE_1_ICP_COUNT * participants
    assert {run["runner_hotkey"] for run in accepted if run["attempt"] == 2} <= set(harness.runner_keys)
    retried_execution_ids = {
        run["scored_run_id"] for run in accepted if int(run["attempt"]) == 2
    }
    retried_execution_runs = [
        run
        for run in service.store.list_runs(round_id, stage=1, kind="execute")
        if run["run_id"] in retried_execution_ids
    ]
    assert len(retried_execution_runs) == expected_abandoned
    assert all(float(run["per_icp_score"]) > 0.0 for run in retried_execution_runs)


@pytest.mark.parametrize(
    "include_license,license_contents,rejection_rule",
    (
        (False, None, "source_license_missing"),
        (True, b"MIT License\n", "source_license_invalid"),
    ),
)
def test_http_finalize_durably_rejects_noncompliant_license_before_credentials_or_review(
    connect, tmp_path, include_license, license_contents, rejection_rule
):
    """The signed HTTP admission path enforces the source license boundary."""

    from fastapi.testclient import TestClient

    from lab_arena.api import create_app

    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    harness.clock.now = datetime.now(timezone.utc)
    configuration = harness.service.create_round(
        datetime.now(timezone.utc) + timedelta(hours=12),
        round_id="arena-2026-10-13-license",
    )
    harness.round_id = configuration["round_id"]
    miner = keypair("svc-miner-License-Missing")
    harness.chain.registered.append(miner.ss58_address)
    payload = flavor_source_archive(
        rejection_rule,
        include_license=include_license,
        license_contents=license_contents,
    )
    facts = source_bundle.validate_source_archive(payload)

    presign = contracts.build_signed_request(
        scope=contracts.SCOPE_SUBMISSION_PRESIGN,
        round_id=harness.round_id,
        hotkey=miner.ss58_address,
        body={
            "source_size_bytes": facts["source_size_bytes"],
            "consent": {"public_rerun": True},
        },
        timestamp=int(harness.clock().timestamp()),
        sign_message=lambda message: miner.sign(message.encode()).hex(),
    )
    with TestClient(create_app(harness.service)) as http:
        presigned = http.post(
            "/arena/v1/submissions/presign",
            content=json.dumps(presign),
            headers={"content-type": "application/json"},
        )
        assert presigned.status_code == 200
        target = presigned.json()
        harness.objects.put(target["source_ref"], payload)
        finalize = contracts.build_signed_request(
            scope=contracts.SCOPE_SUBMISSION_FINALIZE,
            round_id=harness.round_id,
            hotkey=miner.ss58_address,
            body={
                "submission_id": target["submission_id"],
                "source_ref": target["source_ref"],
                "source_size_bytes": facts["source_size_bytes"],
                "credentials": {
                    "openrouter_api_key": CANARY_OPENROUTER_KEY,
                    "openrouter_management_key": CANARY_OPENROUTER_MANAGEMENT_KEY,
                    "deepline_api_key": CANARY_DEEPLINE_KEY,
                },
            },
            timestamp=int(harness.clock().timestamp()),
            sign_message=lambda message: miner.sign(message.encode()).hex(),
        )
        rejected = http.post(
            "/arena/v1/submissions/%s/finalize" % target["submission_id"],
            content=json.dumps(finalize),
            headers={"content-type": "application/json"},
        )
        assert rejected.status_code == 400
        assert rejected.json() == {
            "status": "rejected",
            "code": "submission_rejected:%s" % rejection_rule,
            "detail": (
                "Include the complete AGPL-3.0 license in LICENSE beside "
                "harness.py. Required text: %s"
                % source_bundle.REQUIRED_LICENSE_REFERENCE
            ),
        }
        persisted = http.get(
            "/arena/v1/submissions/%s" % target["submission_id"]
        )

    status = persisted.json()
    assert persisted.status_code == 200
    assert status["status"] == "rejected"
    assert status["rejection_rule"] == rejection_rule
    assert status["code_review"]["status"] == "pending"
    assert harness.review_transport.review_requests == []
    for provider in ("openrouter", "deepline", "scrapingdog"):
        assert harness.service.store.get_submission_credential(
            target["submission_id"], miner.ss58_address, provider
        ) is None


def test_validators_complete_a_round_over_the_http_api(isolated_lifecycle_connect, tmp_path, monkeypatch):
    """A real runner API client completes the current two-stage competition."""

    from fastapi.testclient import TestClient

    from lab_arena.api import create_app

    connect = isolated_lifecycle_connect
    harness = Harness(connect, tmp_path, challengers=["Http-A", "Http-B"], runners=["alpha", "beta"])
    with TestClient(create_app(harness.service)) as client:
        calls = {"post": 0, "get": 0}
        original_post, original_get = client.post, client.get

        def counted_post(*args, **kwargs):
            calls["post"] += 1
            return original_post(*args, **kwargs)

        def counted_get(*args, **kwargs):
            calls["get"] += 1
            return original_get(*args, **kwargs)

        client.post, client.get = counted_post, counted_get
        harness.api_factory = lambda: rn.HttpArenaApiClient("http://localhost", client=client)
        harness.clock.now = datetime.now(timezone.utc)
        configuration = harness.service.create_round(
            datetime.now(timezone.utc) + timedelta(minutes=30),
            round_id="arena-2026-10-13-http",
        )
        harness.round_id = configuration["round_id"]

        miner = keypair("svc-miner-Http-A")
        harness.chain.registered.append(miner.ss58_address)
        payload = flavor_source_archive("Http-A")
        facts = source_bundle.validate_source_archive(payload, require_license=True)
        envelope = contracts.build_signed_request(
            scope=contracts.SCOPE_SUBMISSION_PRESIGN,
            round_id=harness.round_id,
            hotkey=miner.ss58_address,
            body={
                "source_size_bytes": facts["source_size_bytes"],
                "consent": {"public_rerun": True},
            },
            timestamp=int(harness.clock().timestamp()),
            sign_message=lambda message: miner.sign(message.encode()).hex(),
        )
        presigned = original_post(
            "http://localhost/arena/v1/submissions/presign",
            content=json.dumps(envelope),
            headers={"content-type": "application/json"},
        )
        assert presigned.status_code == 200
        target = presigned.json()
        submission_id = target["submission_id"]
        harness.flavors[submission_id] = "Http-A"
        status = original_get("http://localhost/arena/v1/submissions/%s" % submission_id)
        assert status.status_code == 200 and status.json()["status"] == "uploading"
        harness.objects.put(target["source_ref"], payload)
        finalize = contracts.build_signed_request(
            scope=contracts.SCOPE_SUBMISSION_FINALIZE,
            round_id=harness.round_id,
            hotkey=miner.ss58_address,
            body={
                "submission_id": submission_id,
                "source_ref": target["source_ref"],
                "source_size_bytes": facts["source_size_bytes"],
                "credentials": {
                    "openrouter_api_key": CANARY_OPENROUTER_KEY,
                    "openrouter_management_key": CANARY_OPENROUTER_MANAGEMENT_KEY,
                    "deepline_api_key": CANARY_DEEPLINE_KEY,
                },
            },
            timestamp=int(harness.clock().timestamp()),
            sign_message=lambda message: miner.sign(message.encode()).hex(),
        )
        finalized = original_post(
            "http://localhost/arena/v1/submissions/%s/finalize" % submission_id,
            content=json.dumps(finalize),
            headers={"content-type": "application/json"},
        )
        assert finalized.status_code == 200
        status = original_get("http://localhost/arena/v1/submissions/%s" % submission_id)
        assert status.status_code == 200 and status.json()["status"] == "accepted"

        assert harness.service.advance_round(harness.round_id)["status"] == "waiting"
        harness.submit("Http-B", harness.round_id)
        harness.clock.advance_to(harness.schedule()["submission_cutoff"])
        assert harness.service.advance_round(harness.round_id)["status"] == "ok"
        participants = harness.service.store.get_round(harness.round_id)["participants"]
        for participant in participants:
            harness.flavors.setdefault(participant["submission_id"], "PublicBaseline")
        harness.sandbox.empty_outputs.add(("PublicBaseline", 7))

        _run_stage_one_to_scoring(harness, len(participants), runners=2)
        harness.advance_until("published", runners=2)
        assert calls["post"] > 0

        public = original_get("http://localhost/arena/v1/rounds/%s" % harness.round_id)
        assert public.status_code == 200
        row = harness.service.store.get_round(harness.round_id)
        decision = row["publication_doc"]["king_decision"]
        winner = decision["winner_submission_id"] or row["publication_doc"][
            "final_ranking"
        ][0]["submission_id"]
        results = original_get(
            "http://localhost/arena/v1/rounds/%s/results/%s" % (harness.round_id, winner)
        )
        assert results.status_code == 200
        public_scores = results.json()["scores"]["stage_1"] + results.json()["scores"]["stage_2"]
        assert len(public_scores) == 20
        benchmark = original_get("http://localhost/arena/v1/rounds/%s/benchmark" % harness.round_id)
        assert benchmark.status_code == 200
        public_positions = {icp["icp_position"] for icp in benchmark.json()["icps"]}
        assert len(public_positions) == 20
        assert {score["icp_position"] for score in public_scores} == public_positions
        assert benchmark.json()["disclosure_policy"] == "all_20_next_day"
        assert benchmark.json()["private_icp_count"] == 0
        baseline_id = next(p["submission_id"] for p in row["participants"] if p["is_king"])
        baseline_public = original_get(
            "http://localhost/arena/v1/rounds/%s/results/%s" % (harness.round_id, baseline_id)
        ).json()
        assert len(baseline_public["outputs"]) == 20
        baseline_runs = [run for run in harness.service.store.list_runs(
            harness.round_id, kind="execute", status="accepted"
        ) if run["submission_id"] == baseline_id]
        empty_run = next(run for run in baseline_runs if run["icp_position"] == 7)
        assert empty_run["terminal_cause"] == "accepted"
        assert float(empty_run["per_icp_score"]) == 0.0
        empty_output = json.loads(harness.service._objects.get_bounded(
            empty_run["output_ref"], 4 * 1024 * 1024
        ))
        assert empty_output["companies"] == []
        current = original_get("http://localhost/arena/v1/current")
        assert current.status_code == 200
        assert row["king_outcome"] == "no_king"
        assert current.json()["king"] is None


def test_rounds_overlap_and_every_request_names_its_round(isolated_lifecycle_connect, tmp_path):
    """Requests stay bound to their round while a later round is open."""

    connect = isolated_lifecycle_connect
    harness = Harness(connect, tmp_path, challengers=["Over-A", "Over-B"], runners=["alpha"])
    service = harness.service
    reason = sorted(svc.CANCEL_REASONS.values())[0]
    for row in service.active_rounds():
        service.cancel(row["round_id"], reason)

    harness.clock.now = datetime.now(timezone.utc)
    cutoff = datetime.now(timezone.utc) + timedelta(minutes=30)
    first = service.create_round(cutoff, round_id="arena-2026-11-02-over")
    harness.round_id = first["round_id"]
    for flavor in harness.challengers:
        harness.submit(flavor, harness.round_id)
    harness.clock.advance_to(harness.schedule()["submission_cutoff"])
    assert service.advance_round(harness.round_id)["status"] == "ok"
    first_id = harness.round_id
    participants = service.store.get_round(first_id)["participants"]
    for participant in participants:
        harness.flavors.setdefault(participant["submission_id"], "PublicBaseline")

    harness.clock.now = datetime.now(timezone.utc)
    second = service.create_round(
        datetime.now(timezone.utc) + timedelta(minutes=30),
        round_id="arena-2026-11-03-over",
    )
    second_id = second["round_id"]
    current = service.public_current()
    assert current["open_round"]["round_id"] == second_id
    assert first_id in {row["round_id"] for row in current["running_rounds"]}
    harness.submit("Over-C", second_id)

    with pytest.raises(svc.ServiceError) as closed:
        harness.submit("Over-D", first_id)
    assert closed.value.code == "submission_window_closed"
    unknown_miner = keypair("svc-miner-Over-E")
    unknown_payload = flavor_source_archive("Over-E")
    unknown_facts = source_bundle.validate_source_archive(unknown_payload)
    unknown_envelope = contracts.build_signed_request(
        scope=contracts.SCOPE_SUBMISSION_PRESIGN,
        round_id="arena-2099-01-01",
        hotkey=unknown_miner.ss58_address,
        body={
            "source_size_bytes": unknown_facts["source_size_bytes"],
            "consent": {"public_rerun": True},
        },
        timestamp=int(harness.clock().timestamp()),
        sign_message=lambda message: unknown_miner.sign(message.encode()).hex(),
    )
    with pytest.raises(svc.ServiceError) as unknown:
        service.handle_submission_presign(unknown_envelope)
    assert unknown.value.code == "round_unknown"

    harness.round_id = first_id
    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert service.advance_round(first_id)["assignments"] == contracts.STAGE_1_ICP_COUNT * len(participants)
    key = keypair("svc-runner-alpha")

    def claim(round_id):
        envelope = contracts.build_signed_request(
            scope=contracts.SCOPE_CLAIM,
            round_id=round_id,
            hotkey=key.ss58_address,
            body={"declared_parallelism": 1},
            timestamp=int(harness.clock().timestamp()),
            sign_message=lambda message: key.sign(message.encode()).hex(),
        )
        return service.handle_claim(envelope)

    assert claim(second_id)["status"] != "leased"
    with pytest.raises(svc.ServiceError) as bad_claim:
        claim("arena-2099-01-01")
    assert bad_claim.value.code == "round_unknown"

    cache = FakeExportImageCache(
        harness.tmp / "images-follower",
        lambda reference, digest, target: (target / "rootfs").mkdir(),
    )
    (harness.tmp / "work-follower").mkdir(exist_ok=True)
    follower_api = InProcessApi(service)
    follower = rn.Runner(
        rn.RunnerConfig(
            round_id=None,
            identity=rn.RunnerIdentity(
                hotkey=key.ss58_address,
                sign=lambda message: key.sign(message.encode()).hex(),
            ),
            api=follower_api,
            sandbox_runtime=harness.sandbox,
            image_cache=cache,
            source_cache=rn.SourceCache(
                harness.tmp / "sources-follower",
                follower_api.source,
                dependency_installer=lambda _requirements, _target: None,
            ),
            work_dir=harness.tmp / "work-follower",
            max_parallel_runs=4,
            evaluation_date="2026-11-02",
            clock=harness.clock,
            completion_retry_seconds=(0.0, 0.0),
        )
    )
    scheduled_now = harness.clock.now
    harness.clock.now = datetime.now(timezone.utc)
    try:
        while follower.run_once():
            pass
    finally:
        follower.close()
        harness.clock.now = scheduled_now
    assert follower.round_ids == [first_id]
    assert not [completion for completion in follower.completed if completion.get("error")]
    harness.advance_until("published", runners=1)
    assert service.store.get_round(second_id)["status"] == "open"
    scheduled = harness.clock.now
    harness.clock.now = datetime.now(timezone.utc)
    assert service.public_current()["open_round"]["round_id"] == second_id
    harness.clock.now = scheduled
    service.cancel(second_id, reason)
    assert_canary_absent(harness, connect)


def test_daily_rounds_are_created_only_when_no_round_is_open_and_skip_dates_that_exist(connect, tmp_path):
    """The driver's round creation: opt-in, one round at a time, idempotent, next day when a date's round exists."""

    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    service = harness.service
    reason = sorted(svc.CANCEL_REASONS.values())[0]
    # Earlier tests in this database may have left a round mid-stage: one round at a time means
    # "existing" until it ends, so end them, then start from a quiet Arena in December.
    while service.current_round() is not None:
        service.cancel(service.current_round()["round_id"], reason)
    harness.clock.advance_to("2026-12-01T12:00:00Z")
    assert service.ensure_daily_round()["status"] == "disabled"  # no cutoff hour: the operator creates rounds
    harness.daily_cutoff_hour_utc = 0
    harness.service = harness.build_service()
    service = harness.service
    # 12:00 UTC on 2026-12-01 with a six-hour window: the next midnight is 2026-12-02.
    created = service.ensure_daily_round()
    assert created["status"] == "created" and created["round_id"] == "arena-2026-12-02" and created["cutoff"] == "2026-12-02T00:00:00Z"
    assert service.ensure_daily_round() == {"status": "existing", "round_id": "arena-2026-12-02", "round_status": "open"}
    assert service.store.get_round("arena-2026-12-02")["configuration_doc"]["schedule"]["submission_cutoff"] == "2026-12-02T00:00:00Z"
    # The window rule: at 20:00 UTC, midnight is under six hours away, so the round is the day after.
    harness.clock.advance_to("2026-12-01T20:00:00Z")
    service.cancel("arena-2026-12-02", reason)
    assert service.store.get_round("arena-2026-12-02")["status"] == "cancelled"
    following = service.ensure_daily_round()
    assert following["status"] == "created" and following["round_id"] == "arena-2026-12-03"
    # A date whose round already exists is skipped even inside the window.
    service.cancel("arena-2026-12-03", reason)
    harness.clock.advance_to("2026-12-01T12:00:00Z")
    assert service.ensure_daily_round()["round_id"] == "arena-2026-12-04"


class FlakyObjectStore:
    """Every distinct result write fails once; reads pass through."""

    def __init__(self, inner):
        self._inner = inner
        self._failed_once = set()
        self.failures = 0

    def put(self, key, data):
        if "/sources/" in key:
            return self._inner.put(key, data)
        if key not in self._failed_once:
            self._failed_once.add(key)
            self.failures += 1
            raise OSError("object store unavailable")
        return self._inner.put(key, data)

    def allow(self, key):
        self._failed_once.add(key)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_result_writes_retry_after_transient_object_store_failures(isolated_lifecycle_connect, tmp_path):
    """A transient result-store failure does not lose or duplicate a run."""

    connect = isolated_lifecycle_connect
    harness = Harness(connect, tmp_path, challengers=["Flaky-A"], runners=["alpha"])
    flaky = FlakyObjectStore(harness.objects)
    harness.objects = flaky
    harness.service = harness.build_service()
    from fastapi.testclient import TestClient
    from lab_arena.api import create_app
    # Keep one app loop for concurrent requests, as in the real ASGI server.
    # Per-request TestClient portals cannot share the app's async limiters.
    with TestClient(create_app(harness.service), raise_server_exceptions=False) as client:
        harness.api_factory = lambda: rn.HttpArenaApiClient("http://localhost", client=client)
        configuration = harness.service.create_round(
            datetime.now(timezone.utc) + timedelta(minutes=30),
            round_id="arena-2026-10-15-flaky",
        )
        harness.round_id = configuration["round_id"]
        harness.submit("Flaky-A", harness.round_id)

        # This test targets runner result delivery. The benchmark write has a
        # separate driver retry boundary and is allowed through here.
        flaky.allow("arena/%s/benchmark.json" % harness.round_id)
        harness.clock.advance_to(harness.schedule()["submission_cutoff"])
        assert harness.service.advance_round(harness.round_id)["status"] == "ok"
        participants = harness.service.store.get_round(harness.round_id)["participants"]
        for participant in participants:
            harness.flavors.setdefault(participant["submission_id"], "PublicBaseline")

        _run_stage_one_to_scoring(harness, len(participants), runners=1)
        harness.advance_until("published", runners=1)
        assert flaky.failures > 0
        row = harness.service.store.get_round(harness.round_id)
        decision = row["publication_doc"]["king_decision"]
        winner = decision["winner_submission_id"] or row["publication_doc"][
            "final_ranking"
        ][0]["submission_id"]
        results = harness.service.public_results(harness.round_id, winner)
        assert len(results["scores"]["stage_1"]) + len(results["scores"]["stage_2"]) == 20
        attempts = harness.service.store.list_runs(harness.round_id)
        assert all(int(run["attempt"]) == 1 for run in attempts)
        assert_canary_absent(harness, connect)



def test_a_banned_miner_cannot_submit_to_the_frozen_round(connect, tmp_path):
    harness = Harness(connect, tmp_path, challengers=[], runners=["alpha"])
    service = harness.service
    reason = sorted(svc.CANCEL_REASONS.values())[0]
    while service.current_round() is not None:
        service.cancel(service.current_round()["round_id"], reason)
    miner = keypair("svc-miner-Banned")
    harness.banned.append(miner.ss58_address)
    configuration = service.create_round(datetime.now(timezone.utc) + timedelta(hours=12), round_id="arena-2026-09-03-ban")
    harness.round_id = configuration["round_id"]
    harness.clock.advance_to(configuration["schedule"]["submission_open"])
    facts = source_bundle.validate_source_archive(flavor_source_archive("Banned"))
    envelope = contracts.build_signed_request(
        scope=contracts.SCOPE_SUBMISSION_PRESIGN,
        round_id=harness.round_id,
        hotkey=miner.ss58_address,
        body={
            "source_size_bytes": facts["source_size_bytes"],
            "consent": {"public_rerun": True},
        },
        timestamp=int(harness.clock().timestamp()),
        sign_message=lambda message: miner.sign(message.encode()).hex(),
    )
    with pytest.raises(svc.ServiceError) as refused:
        service.handle_submission_presign(envelope)
    assert refused.value.code == "hotkey_banned"


@pytest.fixture(scope="module")
def historical_main_database():
    yield from database_with_lab_arena_migration(CURRENT_PROVIDER_SERVICE_MIGRATIONS)


@pytest.fixture(scope="module")
def historical_main_connect(historical_main_database):
    pg, dsn = historical_main_database
    return lambda: pg.connect(**dsn)


from tests.lab_arena.historical_service_harness import HistoricalStoreHarnessMixin, freeze_historical_intake_dates


# Only this module's active test owns these pools. Other fixtures and offline
# tools import Harness and must not have their stores retained here.
_SERVICE_TRANSPORTS: List[Any] | None = None


@pytest.fixture(autouse=True)
def close_service_transports():
    """Each test owns its service pools although this module shares one DB."""
    global _SERVICE_TRANSPORTS
    previous = _SERVICE_TRANSPORTS
    transports = []
    _SERVICE_TRANSPORTS = transports
    try:
        yield
    finally:
        try:
            while transports:
                transports.pop().close()
        finally:
            _SERVICE_TRANSPORTS = previous


def test_round_fixture_restores_owner_when_transport_close_fails():
    class BrokenTransport:
        def close(self):
            raise RuntimeError("test transport close failed")

    previous = _SERVICE_TRANSPORTS
    cleanup = close_service_transports.__wrapped__()
    next(cleanup)
    _SERVICE_TRANSPORTS.append(BrokenTransport())
    with pytest.raises(RuntimeError, match="test transport close failed"):
        cleanup.close()
    assert _SERVICE_TRANSPORTS is previous


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
def test_round_fixture_closes_current_and_rebuilt_service_pools(
    connect, tmp_path, monkeypatch, historical, interrupted,
):
    # Keep service cycles alive: cleanup must not depend on the garbage
    # collector running before the shared database reaches max_connections.
    previous = _SERVICE_TRANSPORTS
    cleanup = close_service_transports.__wrapped__()
    next(cleanup)
    connections = []
    observer = connect()
    observer.autocommit = True
    try:
        harness_type = _FrozenServiceHarness if historical else Harness
        harness = harness_type(connect, tmp_path, challengers=[], runners=["alpha"])
        original = harness.service
        harness.service = harness.build_service()
        reopened = harness.make_store()
        stores = [original.store, harness.service.store, reopened]
        backend_pids = []
        for store in stores:
            transport = store._transport
            borrowed = [transport._acquire() for _ in range(transport._pool_size)]
            connections.extend(borrowed)
            for connection in borrowed:
                with connection.cursor() as cursor:
                    cursor.execute("SELECT pg_backend_pid()")
                    backend_pids.append(cursor.fetchone()[0])
                transport._release(connection)
        with observer.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM pg_stat_activity WHERE pid = ANY(%s)", (backend_pids,))
            assert cursor.fetchone()[0] == len(connections)
        if interrupted:
            cleanup.close()
        else:
            assert next(cleanup, None) is None
        assert _SERVICE_TRANSPORTS is previous
        assert all(connection.closed for connection in connections)
        # Backend exit follows client close asynchronously. Wait only for
        # session shutdown, without retrying any service operation.
        deadline = time.monotonic() + 3
        while True:
            with observer.cursor() as cursor:
                cursor.execute("SELECT count(*) FROM pg_stat_activity WHERE pid = ANY(%s)", (backend_pids,))
                remaining = cursor.fetchone()[0]
            if remaining == 0 or time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        assert remaining == 0
        # Imported Harness users outside this module's test fixture retain
        # responsibility for their own store lifetime; no global owner grows.
        with monkeypatch.context() as patch:
            patch.setitem(globals(), "_SERVICE_TRANSPORTS", None)
            standalone = harness.make_store()
            try:
                assert _SERVICE_TRANSPORTS is None
                assert standalone._transport not in previous
            finally:
                standalone.close()
    finally:
        assert next(cleanup, None) is None
        # Also release sessions on the pre-fix regression failure.
        for connection in connections:
            connection.close()
        observer.close()


class _FrozenServiceHarness(HistoricalStoreHarnessMixin, Harness):
    """Only this module's frozen provider SQL tests use historical projections."""

    def make_store(self):
        store = super().make_store()
        if _SERVICE_TRANSPORTS is not None:
            _SERVICE_TRANSPORTS.append(store._transport)
        return store

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sandbox.scorer = _historical_deterministic_scorer
        self.clock.now = datetime.now(timezone.utc)

    def build_service(self):
        service = super().build_service()
        service.config.defaults = replace(
            service.config.defaults, integrity_from=None, normalize_intent_scale=True,
        )
        commit = service.commit_benchmark

        def commit_historical(round_id):
            result = commit(round_id)
            if result.get("status") == "ok":
                # Retain the legacy judge's grading date after normal admission
                # and commit. All execution windows and source evidence stay real.
                freeze_historical_intake_dates(self, "2026-09-02")
                with self.connect() as connection, connection.cursor() as cursor:
                    cursor.execute("SET LOCAL session_replication_role=replica")
                    cursor.execute(
                        "UPDATE public.lab_arena_rounds SET evaluation_date='2026-09-02',icp_set_date='2026-09-01',"
                        "created_at=CASE WHEN configuration_doc->>'mode'='shadow' THEN "
                        "'2026-09-02T00:00:00Z'::timestamptz ELSE created_at END WHERE round_id=%s",
                        (round_id,),
                    )
                service._invalidate_hot_round()
            return result

        service.commit_benchmark = commit_historical
        return service

    def objects_key(self):
        # A promoted source must survive across test harnesses on the same DB.
        with self.connect() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT pg_postmaster_start_time()::text")
            identity = str(connection.info.port) + cursor.fetchone()[0]
        return "frozen-service-" + hashlib.sha256(identity.encode()).hexdigest()[:12]


def _assert_baseline_publication_held(harness):
    result = harness.service.publish(harness.round_id)
    assert result == {"status": "retry", "round_status": "scored", "reason": "baseline_incomplete"}
    row = harness.service.store.get_round(harness.round_id)
    assert row["publication_doc"] is None
    assert row["reward_basis_doc"] is None and row["reward_activated_at"] is None


def _assert_judge_publication_held(harness, *, stage, runners):
    harness.advance_until("stage%d_judged" % stage, runners=runners)
    result = harness.service.advance_round(harness.round_id)
    assert result["status"] == "retry" and result["reason"] == "judge_incomplete", result
    row = harness.service.store.get_round(harness.round_id)
    assert row["publication_doc"] is None and row["reward_activated_at"] is None
    return row


def test_all_failed_baseline_keeps_model_zero_rows_without_publication(
    historical_main_connect, tmp_path
):
    harness = _FrozenServiceHarness(historical_main_connect, tmp_path, challengers=[], runners=["alpha"])
    prior_published = harness.service.latest_published_round()
    _start_round(harness, day=7, epoch=24840)
    participants = harness.service.store.get_round(harness.round_id)["participants"]
    baseline = next(
        participant for participant in participants if participant["is_king"]
    )
    harness.broken.add(baseline["submission_id"])

    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    harness.advance_until("scored", runners=1)
    _assert_baseline_publication_held(harness)

    runs = harness.service.store.list_runs(
        harness.round_id,
        submission_id=baseline["submission_id"],
        kind="execute",
    )
    scored = [run for run in runs if run["per_icp_score"] is not None]
    assert len(scored) == contracts.BENCHMARK_ICP_COUNT
    assert all(float(run["per_icp_score"]) == 0.0 for run in scored)
    row = harness.service.store.get_round(harness.round_id)
    assert row["publication_doc"] is None
    assert harness.service.latest_published_round() == prior_published

    harness.service.cancel(harness.round_id, svc.CANCEL_REASONS["operator"])


def test_partial_baseline_preserves_numeric_scores_without_false_publication(historical_main_connect, tmp_path):
    harness = _FrozenServiceHarness(historical_main_connect, tmp_path, challengers=[], runners=["alpha"])
    _start_round(harness, day=8, epoch=24860)
    participants = harness.service.store.get_round(harness.round_id)["participants"]
    baseline = next(
        participant for participant in participants if participant["is_king"]
    )
    original_run_icp = harness.sandbox.run_icp

    def run_icp(spec, **kwargs):
        if spec.source_dir is None:
            return original_run_icp(spec, **kwargs)
        document = json.loads(
            (spec.input_dir / runtime.INPUT_FILE_NAME).read_text(encoding="utf-8")
        )
        submission_id = spec.source_dir.parent.name.removeprefix("submission-")
        position = int(str(document["icp"]["icp_id"]).rsplit("_", 1)[-1]) - 1
        if submission_id == baseline["submission_id"] and position != 0:
            return runtime.fake_result(
                exit_code=1, output_bytes=None, stderr=b"model failure"
            )
        return original_run_icp(spec, **kwargs)

    harness.sandbox.run_icp = run_icp
    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    harness.advance_until("scored", runners=1)
    _assert_baseline_publication_held(harness)
    runs = [run for run in harness.service.store.list_runs(
        harness.round_id, submission_id=baseline["submission_id"], kind="execute",
    ) if run["per_icp_score"] is not None]
    assert len(runs) == 20
    assert sum(float(run["per_icp_score"]) == 0 for run in runs) == 19
    assert verify.stage_score([run["per_icp_score"] for run in runs], 20) > 0
    with pytest.raises(svc.ServiceError, match="results_not_public"):
        harness.service.public_results(harness.round_id, baseline["submission_id"])
    harness.service.cancel(harness.round_id, svc.CANCEL_REASONS["operator"])


def test_publish_holds_existing_scored_state_with_missing_baseline_score(
    historical_main_connect, tmp_path, monkeypatch
):
    harness = _FrozenServiceHarness(historical_main_connect, tmp_path, challengers=[], runners=["alpha"])
    _start_round(harness, day=9, epoch=24880)
    participants = harness.service.store.get_round(harness.round_id)["participants"]
    baseline = next(
        participant for participant in participants if participant["is_king"]
    )
    harness.clock.advance_to(harness.schedule()["stage_1_start"])
    assert harness.service.advance_round(harness.round_id)["status"] == "ok"
    harness.advance_until("scored", runners=1)

    source = next(run for run in harness.service.store.list_runs(
        harness.round_id, kind="execute", submission_id=baseline["submission_id"],
    ) if run["status"] == "accepted")
    with historical_main_connect() as connection, connection.cursor() as cursor:
        cursor.execute("SET LOCAL session_replication_role=replica")
        cursor.execute("UPDATE public.lab_arena_runs SET per_icp_score=NULL WHERE run_id=%s", (source["run_id"],))
    _assert_baseline_publication_held(harness)
    harness.service.cancel(harness.round_id, svc.CANCEL_REASONS["operator"])


def test_persistent_stage_one_judge_failure_keeps_work_without_publication(historical_main_connect, tmp_path):
    harness = _FrozenServiceHarness(
        historical_main_connect,
        tmp_path,
        challengers=["JudgeFailOne", "JudgePassOne"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=10, epoch=30100)
    failed = next(
        participant
        for participant in harness.service.store.get_round(harness.round_id)[
            "participants"
        ]
        if harness.flavors[participant["submission_id"]] == "JudgeFailOne"
    )
    harness.sandbox.judge_failures.add(("JudgeFailOne", 0))
    _run_stage_one_to_scoring(harness, participants, runners=2)
    harness.run_stage_with_runners(2)

    closed = harness.service.advance_round(harness.round_id)
    _assert_judge_publication_held(harness, stage=1, runners=2)

    row = harness.service.store.get_round(harness.round_id)
    assert closed["status"] == "closed"
    assert closed["round_status"] == "stage1_judged"
    assert closed["incomplete_assignments"] == 1
    assert row["status"] == "stage1_judged" and row["cancel_reason"] is None
    assert row["publication_doc"] is None and row["reward_activated_at"] is None
    score_runs = harness.service.store.list_runs(
        harness.round_id,
        stage=1,
        submission_id=failed["submission_id"],
        kind="score",
    )
    failed_score_runs = [run for run in score_runs if run["status"] == "failed"]
    assert len(failed_score_runs) == 2
    assert {run["terminal_cause"] for run in failed_score_runs} == {"judge_error"}
    assert {int(run["attempt"]) for run in failed_score_runs} == {1, 2}
    assert {
        tuple(sorted(run["result_doc"]["failure_diagnostic"].items()))
        for run in failed_score_runs
    } == {
        (("error_class", "missing_output"), ("stage", "sandbox_output"))
    }
    assert all(
        set(run["result_doc"])
        == {
            "schema_version",
            "resource_summary",
            "started_at",
            "finished_at",
            "terminal_status",
            "failure_diagnostic",
        }
        for run in failed_score_runs
    )
    execute_runs = harness.service.store.list_runs(
        harness.round_id,
        stage=1,
        kind="execute",
    )
    affected = [
        run for run in execute_runs
        if run["submission_id"] == failed["submission_id"]
        and run["icp_position"] == 0
    ]
    assert len(affected) == 1 and affected[0]["per_icp_score"] is None

    harness.service.cancel(harness.round_id, svc.CANCEL_REASONS["operator"])


def test_systemic_verifier_reason_survives_completion_and_blocks_publication(
    historical_main_connect, tmp_path, monkeypatch
):
    import os

    from lab_arena import quality_policy, scorer_entrypoint

    harness = _FrozenServiceHarness(
        historical_main_connect,
        tmp_path,
        challengers=["BlockedReason", "BlockedReasonPass"],
        runners=["alpha"],
    )
    # The module database retains prior rounds; day 24 belongs to the late
    # completion test above and is already closed to new submissions.
    participants = _start_round(harness, day=25, epoch=30425)
    _run_stage_one_to_scoring(harness, participants, runners=1)
    original_run_icp = harness.sandbox.run_icp
    scorer_calls = 0

    def run_icp(spec, **kwargs):
        document = json.loads(
            (spec.input_dir / runtime.INPUT_FILE_NAME).read_text()
        )
        companies = list(document.get("companies") or [])
        blocked = (
            document.get("schema_version") == scoring.SCORING_INPUT_SCHEMA_VERSION
            and companies
            and str(companies[0].get("company_name") or "").startswith(
                "BlockedReason Company"
            )
            and int(str(document["icp"]["icp_id"]).rsplit("_", 1)[-1]) == 1
        )
        if not blocked:
            return original_run_icp(spec, **kwargs)

        def fixed_scorer(_policy, **_kwargs):
            def score(batch, icp, _is_reference_model):
                nonlocal scorer_calls
                scorer_calls += 1
                scored, _ = verify.bucket_skip(icp, batch)
                return [
                    {
                        "final_score": 0.0,
                        "failure_reason": "Company fit unavailable",
                        "intent_signals_detail": [],
                        "verifier_gate_receipts": [
                            {
                                "gate": "company_fit",
                                "decision": "unavailable",
                                "failure_reason_code": "provider_error",
                            }
                        ],
                    }
                    for _ in scored
                ]

            return score

        saved_environment = dict(os.environ)
        try:
            with monkeypatch.context() as patch:
                # Each production judge starts in a fresh process. Earlier
                # unit tests may leave inert provider keys in this process.
                for name in scoring.CREDENTIAL_ENV_NAMES:
                    patch.delenv(name, raising=False)
                patch.setattr(scoring, "lab_scorer", fixed_scorer)
                patch.setattr(quality_policy, "scorer_enabled", lambda _policy: False)
                output = scorer_entrypoint.score_input(document)
        finally:
            os.environ.clear()
            os.environ.update(saved_environment)
        assert output["reason"] == "provider_error"
        return runtime.fake_result(
            exit_code=0,
            output_bytes=json.dumps(output).encode(),
        )

    monkeypatch.setattr(harness.sandbox, "run_icp", run_icp)
    build_runner = harness.runner
    monkeypatch.setattr(
        harness,
        "runner",
        lambda index, parallel=4: build_runner(index, parallel=1),
    )
    harness.run_stage_with_runners(1)
    closed = harness.service.advance_round(harness.round_id)

    assert closed["status"] == "closed"
    assert closed["round_status"] == "stage1_judged"
    assert closed["incomplete_assignments"] == 1
    round_row = harness.service.store.get_round(harness.round_id)
    assert round_row["status"] == "stage1_judged"
    failed_runs = [
        run
        for run in harness.service.store.list_runs(
            harness.round_id, stage=1, kind="score"
        )
        if run["status"] == "failed"
        and run["result_doc"].get("failure_diagnostic", {}).get("reason")
        == "provider_error"
    ]
    assert len(failed_runs) == contracts.MAX_ATTEMPTS_PER_ASSIGNMENT
    assert scorer_calls == (
        contracts.MAX_ATTEMPTS_PER_ASSIGNMENT * scoring.MAX_JUDGE_RETRIES
    )
    reopened_store = harness.make_store()
    try:
        reloaded = [reopened_store.get_run(run["run_id"]) for run in failed_runs]
    finally:
        reopened_store.close()
    assert {
        run["result_doc"]["failure_diagnostic"]["reason"] for run in reloaded
    } == {"provider_error"}
    _assert_judge_publication_held(harness, stage=1, runners=1)
    harness.service.cancel(harness.round_id, svc.CANCEL_REASONS["operator"])


def test_exhausted_judge_failure_preserves_receipts_without_partial_scores(
    historical_main_connect, tmp_path
):
    harness = _FrozenServiceHarness(
        historical_main_connect,
        tmp_path,
        challengers=["EarlyCancelFail", "EarlyCancelVisible"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=23, epoch=30423)
    _run_stage_one_to_scoring(harness, participants, runners=2)
    assert len(harness.service.public_benchmark(harness.round_id)["icps"]) == 20
    expected_icps = harness.service.benchmark_icps(harness.round_id)
    store = harness.service.store
    round_participants = store.get_round(harness.round_id)["participants"]
    failing = next(
        participant
        for participant in round_participants
        if harness.flavors[participant["submission_id"]] == "EarlyCancelFail"
    )
    visible = next(
        participant
        for participant in round_participants
        if harness.flavors[participant["submission_id"]] == "EarlyCancelVisible"
    )

    def claim_for(participant, runner_index):
        token = new_lease_token()
        request_id = contracts.new_request_id()
        result = store.claim_assignment(
            round_id=harness.round_id,
            runner_hotkey=harness.runner_keys[runner_index],
            declared_parallelism=1,
            slot_ceiling=1,
            excluded_miner_hotkeys=[
                row["miner_hotkey"]
                for row in round_participants
                if row["submission_id"] != participant["submission_id"]
            ],
            request_id=request_id,
            request_hash=contracts.document_hash({"request_id": request_id}),
            lease_token_hash=hash_lease_token(token),
        )
        assert result["status"] == "leased", result
        return result, token

    accepted, accepted_token = claim_for(visible, 0)
    accepted_ref = "arena/%s/outputs/%s.json" % (
        harness.round_id,
        accepted["run_id"],
    )
    scored_execution = store.get_run(accepted["scored_run_id"])
    companies = json.loads(
        harness.objects.get(scored_execution["output_ref"]).decode("utf-8")
    )["companies"]
    assert companies
    icp = harness.service.benchmark_icps(harness.round_id)[
        int(accepted["icp_position"])
    ]
    harness.objects.put(
        accepted_ref,
        json.dumps(
            scoring.build_scoring_output(
                accepted["scored_run_id"],
                harness.sandbox._score_companies(companies, icp),
            )
        ).encode("utf-8"),
    )
    assert store.complete_attempt(
        run_id=accepted["run_id"],
        lease_token_hash=hash_lease_token(accepted_token),
        result={"terminal_status": "accepted"},
        terminal_cause="accepted",
        output_ref=accepted_ref,
    )["status"] == "accepted"

    first, first_token = claim_for(failing, 0)
    first_failure = store.complete_attempt(
        run_id=first["run_id"],
        lease_token_hash=hash_lease_token(first_token),
        result={"terminal_status": "judge_error"},
        terminal_cause="judge_error",
        output_ref="",
    )
    assert first_failure["confirmation_attempt"] == 2
    assert harness.service.advance_round(harness.round_id) == {
        "status": "waiting",
        "round_status": "stage1_scoring",
    }

    second, second_token = claim_for(failing, 1)
    assert second["assignment_id"] == first["assignment_id"]
    assert int(second["attempt"]) == contracts.MAX_ATTEMPTS_PER_ASSIGNMENT
    decisive_failure_result = {
        "terminal_status": "judge_error",
        "failure_diagnostic": {
            "stage": "scorer",
            "error_class": "judge_error",
            "reason": "source_blocked",
        },
    }
    assert store.complete_attempt(
        run_id=second["run_id"],
        lease_token_hash=hash_lease_token(second_token),
        result=decisive_failure_result,
        terminal_cause="judge_error",
        output_ref="",
    )["status"] == "failed"
    assert store.list_runs(
        harness.round_id, stage=1, status="pending", kind="score"
    )

    waiting = harness.service.advance_round(harness.round_id)
    assert waiting == {
        "status": "waiting",
        "round_status": "stage1_scoring",
    }
    row = store.get_round(harness.round_id)
    assert row["status"] == "stage1_scoring"
    assert store.list_runs(harness.round_id, stage=1, status="pending")

    harness.run_stage_with_runners(2)
    _assert_judge_publication_held(harness, stage=1, runners=2)
    row = store.get_round(harness.round_id)
    assert row["status"] == "stage1_judged"
    assert row["cancel_reason"] is None
    post_close_token = new_lease_token()
    post_close_request_id = contracts.new_request_id()
    post_close = store.claim_assignment(
        round_id=harness.round_id,
        runner_hotkey=harness.runner_keys[0],
        declared_parallelism=1,
        slot_ceiling=1,
        excluded_miner_hotkeys=[],
        request_id=post_close_request_id,
        request_hash=contracts.document_hash({"request_id": post_close_request_id}),
        lease_token_hash=hash_lease_token(post_close_token),
    )
    assert post_close == {"status": "stage_closed", "round_status": "stage1_judged"}

    reopened_store = harness.make_store()
    try:
        persisted_failure = reopened_store.get_run(second["run_id"])
    finally:
        reopened_store.close()
    assert persisted_failure["status"] == "failed"
    assert persisted_failure["result_doc"] == decisive_failure_result

    accepted_after = store.get_run(accepted["run_id"])
    assert accepted_after["status"] == "accepted"
    assert accepted_after["output_ref"] == accepted_ref
    assert len(harness.service.public_benchmark(harness.round_id)["icps"]) == 20
    assert harness.service.benchmark_icps(harness.round_id) == expected_icps
    execution_runs = store.list_runs(
        harness.round_id, stage=1, kind="execute"
    )
    assert len(execution_runs) == contracts.STAGE_1_ICP_COUNT * participants
    assert all(run["status"] == "accepted" for run in execution_runs)
    affected = [
        run for run in execution_runs
        if run["submission_id"] == failing["submission_id"]
        and run["icp_position"] == int(first["icp_position"])
    ]
    assert len(affected) == 1 and affected[0]["per_icp_score"] is None
    assert store.get_run(accepted["scored_run_id"])["per_icp_score"] is None
    assert all(
        run["per_icp_score"] is None
        for run in execution_runs
        if run["submission_id"] == visible["submission_id"]
    )
    harness.service.cancel(harness.round_id, svc.CANCEL_REASONS["operator"])


def test_persistent_final_judge_failure_preserves_stage_one_without_publication(historical_main_connect, tmp_path):
    harness = _FrozenServiceHarness(
        historical_main_connect,
        tmp_path,
        challengers=["JudgeFailFinal", "JudgePassFinal"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=11, epoch=30200)
    _run_stage_one_to_scoring(harness, participants, runners=2)
    harness.advance_until("stage1_scored", runners=2)
    failed = next(
        participant
        for participant in harness.service.store.get_round(harness.round_id)[
            "participants"
        ]
        if harness.flavors[participant["submission_id"]] == "JudgeFailFinal"
    )
    assert failed["submission_id"] in harness.service.store.get_round(
        harness.round_id
    )["finalists"]
    finalists_before = list(
        harness.service.store.get_round(harness.round_id)["finalists"]
    )
    harness.sandbox.judge_failures.add(("JudgeFailFinal", 10))
    harness.advance_until("stage2_scoring", runners=2)
    harness.run_stage_with_runners(2)
    final_scoring_close = datetime.strptime(
        harness.schedule()["final_scoring_close"], "%Y-%m-%dT%H:%M:%SZ"
    ).replace(tzinfo=timezone.utc)
    assert harness.clock.now < final_scoring_close

    closed = harness.service.advance_round(harness.round_id)
    _assert_judge_publication_held(harness, stage=2, runners=2)

    row = harness.service.store.get_round(harness.round_id)
    assert closed["status"] == "closed"
    assert closed["round_status"] == "stage2_judged"
    assert closed["incomplete_assignments"] == 1
    assert row["status"] == "stage2_judged" and row["cancel_reason"] is None
    assert row["finalists"] == finalists_before
    assert row["publication_doc"] is None and row["reward_activated_at"] is None
    execute_runs = harness.service.store.list_runs(
        harness.round_id,
        stage=2,
        submission_id=failed["submission_id"],
        kind="execute",
    )
    assert len(execute_runs) == 10
    affected = [run for run in execute_runs if run["icp_position"] == 10]
    assert len(affected) == 1 and affected[0]["per_icp_score"] is None
    assert all(
        run["per_icp_score"] is None
        for run in execute_runs
        if run["icp_position"] != 10
    )

    assert all(run["per_icp_score"] is not None for run in harness.service.store.list_runs(
        harness.round_id, stage=1, kind="execute",
    ))
    harness.service.cancel(harness.round_id, svc.CANCEL_REASONS["operator"])


def test_miner_credential_failure_keeps_model_and_work_without_inventing_scores(
    historical_main_connect, tmp_path, monkeypatch
):
    harness = _FrozenServiceHarness(
        historical_main_connect,
        tmp_path,
        challengers=["CredentialFail", "CredentialPass"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=15, epoch=30275)
    failed = next(
        participant
        for participant in harness.service.store.get_round(harness.round_id)[
            "participants"
        ]
        if harness.flavors[participant["submission_id"]] == "CredentialFail"
    )
    _run_stage_one_to_scoring(harness, participants, runners=2)
    credentials = harness.service.config.credential_manager
    original_runtime_key = credentials.runtime_key

    def runtime_key(row, provider):
        if row["submission_id"] == failed["submission_id"]:
            return "miner-refused"
        return original_runtime_key(row, provider)

    monkeypatch.setattr(credentials, "runtime_key", runtime_key)
    _assert_judge_publication_held(harness, stage=1, runners=2)

    row = harness.service.store.get_round(harness.round_id)
    assert failed["submission_id"] in {p["submission_id"] for p in row["participants"]}
    score_runs = harness.service.store.list_runs(
        harness.round_id,
        stage=1,
        submission_id=failed["submission_id"],
        kind="score",
    )
    assert score_runs and {run["terminal_cause"] for run in score_runs} == {
        "credential_error"
    }
    assert {int(run["attempt"]) for run in score_runs} == {1}
    execute_runs = harness.service.store.list_runs(
        harness.round_id,
        stage=1,
        submission_id=failed["submission_id"],
        kind="execute",
    )
    assert all(run["per_icp_score"] is None for run in execute_runs)
    harness.service.cancel(harness.round_id, sorted(svc.CANCEL_REASONS.values())[0])


def test_baseline_judge_failure_holds_publication_without_a_false_zero(historical_main_connect, tmp_path):
    harness = _FrozenServiceHarness(
        historical_main_connect,
        tmp_path,
        challengers=["JudgePassAgainstBaseline"],
        runners=["alpha", "beta"],
    )
    participants = _start_round(harness, day=14, epoch=30250)
    harness.sandbox.judge_failures.add(("PublicBaseline", 0))
    _run_stage_one_to_scoring(harness, participants, runners=2)
    harness.run_stage_with_runners(2)

    closed = harness.service.advance_round(harness.round_id)

    assert closed["status"] == "closed"
    assert closed["round_status"] == "stage1_judged"
    assert closed["incomplete_assignments"] == 1
    _assert_judge_publication_held(harness, stage=1, runners=2)
    assert harness.status() == "stage1_judged"
    baseline_id = next(
        participant["submission_id"]
        for participant in harness.service.store.get_round(harness.round_id)["participants"]
        if participant["is_king"]
    )
    affected = [
        run for run in harness.service.store.list_runs(
            harness.round_id, stage=1, submission_id=baseline_id, kind="execute"
        )
        if run["icp_position"] == 0
    ]
    assert len(affected) == 1 and affected[0]["per_icp_score"] is None

    harness.service.cancel(harness.round_id, svc.CANCEL_REASONS["operator"])


# Exact legacy producer from main944; only the frozen harness selects it.
def _historical_deterministic_scorer(companies, icp, is_reference_model):
    assert is_reference_model is False
    scored, _ = verify.bucket_skip(icp, companies)
    rows = []
    for index in scored:
        name = str(companies[index]["company_name"])
        score = 30.0 + int(hashlib.sha256(name.encode()).hexdigest(), 16) % 60
        rows.append({"final_score": float(score), "failure_reason": "", "intent_signals_detail": [], "verifier_gate_receipts": [], "proof_quote": "private"})
    return rows


def test_frozen_and_current_sandbox_scores_keep_distinct_store_protocols():
    icp = daily_icps()[0]
    company = {
        "company_name": "Scorer Control",
        "company_website": "https://scorer-control.example.com",
        "company_linkedin": "", "employee_count": icp["employee_count"][0],
        "industry": icp["industry"], "company_stage": icp["company_stage"],
        "country": "United States", "state": "",
        "fit_summary": "The company matches the ICP.",
        "fit_evidence_urls": ["https://scorer-control.example.com/about"],
        "intent_signals": [{
            "description": "Raised a round",
            "url": "https://scorer-control.example.com/funding",
            "date": "2026-08-01", "why_now": "Funding makes outreach timely.",
            "snippet": "Funding announced", "matched_icp_signal": 0,
        }],
    }
    current = ModelSandbox(flavor_by_submission={}, broken_submissions=set())
    frozen = ModelSandbox(flavor_by_submission={}, broken_submissions=set(),
                          scorer=_historical_deterministic_scorer)
    legacy_rows = frozen._score_companies([company], icp)
    current_rows = current._score_companies([company], icp)
    assert legacy_rows[0]["final_score"] == current_rows[0]["final_score"]
    assert set(legacy_rows[0]) == {
        "final_score", "failure_reason", "intent_signals_detail",
        "verifier_gate_receipts", "proof_quote",
    }
    assert current_rows[0]["company_qualified"] is True
    run = {"run_id": "source", "submission_id": "baseline", "icp_position": 0,
           "status": "accepted", "attempt": 1}

    def records(breakdowns):
        stage = {"rows": [{"submission_id": "baseline", "icp_position": 0,
                           "per_icp_score": breakdowns[0]["final_score"],
                           "breakdowns": breakdowns}]}
        return scoring.run_scores_for_store(stage, [run])

    assert records(legacy_rows) == [{
        "run_id": "source", "per_icp_score": legacy_rows[0]["final_score"],
    }]
    current_records = records(current_rows)
    assert current_records[0]["per_icp_score"] == legacy_rows[0]["final_score"]
    assert current_records[0]["qualification_doc"]["companies"] == [{
        key: current_rows[0][key] for key in (
            "company_index", "company_identity_key", "company_qualified", "duplicate_company",
        )
    }]
    assert frozen._score_companies([], icp) == current._score_companies([], icp) == []


def test_current_sandbox_still_resolves_the_scorer_after_construction(monkeypatch):
    sandbox = ModelSandbox(flavor_by_submission={}, broken_submissions=set())
    calls = []
    rows = [{"final_score": 17.0}]

    def replacement(companies, icp, is_reference_model):
        calls.append((companies, icp, is_reference_model))
        return rows

    monkeypatch.setattr(__import__(__name__, fromlist=["deterministic_scorer"]),
                        "deterministic_scorer", replacement)
    assert sandbox._score_companies(["company"], {"icp_id": "control"}) is rows
    assert calls == [(["company"], {"icp_id": "control"}, False)]


def test_empty_image_round_fixture_does_not_require_physical_export_capacity(tmp_path, monkeypatch):
    monkeypatch.setattr(rn.shutil, "disk_usage", lambda _path: SimpleNamespace(free=0))
    harness = object.__new__(Harness)
    harness.tmp = tmp_path
    harness.round_id = "arena-fixture-disk"
    harness.api_factory = lambda: SimpleNamespace(source=lambda *_args: b"")
    harness.sandbox = object()
    harness.clock = FakeClock(datetime(2026, 9, 1, tzinfo=timezone.utc))

    instance = harness.runner(0)
    with instance._config.image_cache.acquire(SCORER_IMAGE_DIGEST, SCORER_IMAGE_REFERENCE) as rootfs:
        assert rootfs.is_dir()
        assert list(rootfs.iterdir()) == []

    exports = []
    with pytest.raises(rn.RunnerError, match="insufficient disk space for image export"):
        rn.ImageCache(tmp_path / "real-image-guard", lambda *_args: exports.append(True))
    assert exports == []
