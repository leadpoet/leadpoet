"""CI guard: the OpenTelemetry boundary is code-enforced, not discipline.

The gateway's telemetry is a single, explicit, infra-only exporter in
``gateway/observability/otel_bootstrap.py`` (private ``GATEWAY_OTEL_*``
variables, explicit exporter arguments, allowlisted span attributes). This
guard fails the build the moment any change crosses that boundary, so drift
is caught at PR time instead of in production:

1. no auto-instrumentation packages (``opentelemetry-instrumentation-*`` /
   ``opentelemetry-distro``) in requirements;
2. no launch path uses the ``opentelemetry-instrument`` wrapper;
3. nothing sets the GLOBAL tracer provider;
4. the standard ``OTEL_EXPORTER_*`` / ``OTEL_SERVICE_NAME`` /
   ``OTEL_RESOURCE_ATTRIBUTES`` variables appear nowhere (the destination
   and resource must stay explicit and namespaced);
5. OTLP exporter imports exist ONLY inside the bootstrap module (so Langfuse
   or any other integration can never acquire an OTLP exporter);
6. the bootstrap builds a FIXED resource and never uses the SDK's
   env-merging resource factory.
"""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = "gateway/observability/otel_bootstrap.py"
THIS_GUARD = "tests/test_otel_boundary_guard.py"


def _tracked_files() -> list[str]:
    output = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line.strip() for line in output.splitlines() if line.strip()]


def _read(relative: str) -> str:
    try:
        return (REPO_ROOT / relative).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def test_no_auto_instrumentation_packages_in_requirements() -> None:
    offenders = []
    for relative in _tracked_files():
        if not relative.endswith(("requirements.txt", "requirements.lock")):
            continue
        for line in _read(relative).splitlines():
            requirement = line.split("#", 1)[0].strip().lower()
            if requirement.startswith("opentelemetry-instrumentation") or (
                requirement.startswith("opentelemetry-distro")
            ):
                offenders.append(f"{relative}: {line.strip()}")
    assert not offenders, (
        "Auto-instrumentation must never enter the dependency set — it would "
        "instrument DB/HTTP/LLM paths ambiently. Offending lines: "
        f"{offenders}"
    )


def test_no_launch_path_uses_opentelemetry_instrument() -> None:
    offenders = []
    for relative in _tracked_files():
        if relative == THIS_GUARD:
            continue
        if not relative.endswith((".sh", ".bash", "Dockerfile", ".yml", ".yaml", ".py")) and (
            "Dockerfile" not in relative
        ):
            continue
        if "opentelemetry-instrument" in _read(relative):
            offenders.append(relative)
    assert not offenders, (
        "The opentelemetry-instrument launcher wraps the whole process in "
        f"ambient auto-instrumentation. Offending files: {offenders}"
    )


def test_nothing_sets_the_global_tracer_provider() -> None:
    pattern = re.compile(r"set_tracer_provider\s*\(")
    offenders = []
    for relative in _tracked_files():
        if not relative.endswith(".py") or relative == THIS_GUARD:
            continue
        if relative.startswith("tests/"):
            continue
        if pattern.search(_read(relative)):
            offenders.append(relative)
    assert not offenders, (
        "Setting the GLOBAL tracer provider lets any library emit spans "
        "through our exporter. The gateway uses a dedicated local provider "
        f"only. Offending files: {offenders}"
    )


def test_standard_otlp_env_vars_appear_nowhere() -> None:
    pattern = re.compile(
        r"OTEL_EXPORTER_|(?<!GATEWAY_)OTEL_SERVICE_NAME|OTEL_RESOURCE_ATTRIBUTES"
    )
    offenders = []
    for relative in _tracked_files():
        if relative == THIS_GUARD:
            continue
        if not relative.endswith(
            (".py", ".sh", ".bash", ".yml", ".yaml", ".md", ".env", ".example", "Dockerfile")
        ) and "Dockerfile" not in relative:
            continue
        if pattern.search(_read(relative)):
            offenders.append(relative)
    assert not offenders, (
        "The standard OTLP variables must stay UNSET and unreferenced so any "
        "stray exporter or auto-instrumentation has no destination. The "
        "gateway destination is passed explicitly from GATEWAY_OTEL_*. "
        f"Offending files: {offenders}"
    )


def test_otlp_exporter_imports_only_in_bootstrap() -> None:
    pattern = re.compile(r"opentelemetry\.exporter")
    offenders = []
    for relative in _tracked_files():
        if not relative.endswith(".py"):
            continue
        if relative in (BOOTSTRAP, THIS_GUARD):
            continue
        if relative.startswith("tests/"):
            continue
        if pattern.search(_read(relative)):
            offenders.append(relative)
    assert not offenders, (
        "OTLP exporters may exist ONLY inside the gateway bootstrap module — "
        "no other integration (including Langfuse) may acquire one. "
        f"Offending files: {offenders}"
    )


def test_bootstrap_uses_only_namespaced_gateway_variables() -> None:
    source = _read(BOOTSTRAP)
    assert "GATEWAY_OTEL_ENDPOINT" in source
    assert "GATEWAY_OTEL_TOKEN" in source
    # The bootstrap must pass the destination explicitly, never ambiently.
    assert re.search(r"OTLPSpanExporter\(\s*endpoint=", source), (
        "the exporter must be constructed with an explicit endpoint argument"
    )
    assert "OTLPSpanExporter()" not in source, (
        "a bare OTLPSpanExporter() would read ambient OTEL_* variables"
    )


def test_bootstrap_requires_token_and_refuses_ambient_exporter_env() -> None:
    source = _read(BOOTSTRAP)
    assert "token_missing" in source and "if not token" in source, (
        "an empty explicit headers dict lets the pinned exporter fall back "
        "to ambient header variables — a non-empty token must be required"
    )
    assert "_ambient_exporter_env_names" in source and (
        "gateway_otel_bootstrap_refused" in source
    ), (
        "a CI grep cannot see env vars injected by a restart script or the "
        "live process environment — the bootstrap must refuse initialization "
        "at runtime when ambient exporter variables are present"
    )


def test_bootstrap_service_name_is_a_constant() -> None:
    source = _read(BOOTSTRAP)
    assert re.search(r'^SERVICE_NAME = "leadpoet-gateway"$', source, re.M), (
        "the service identity must be a fixed constant"
    )
    assert "GATEWAY_OTEL_SERVICE_NAME" not in source, (
        "the service name must not be an arbitrary environment value"
    )


def test_bootstrap_builds_a_fixed_resource() -> None:
    source = _read(BOOTSTRAP)
    assert "Resource.create(" not in source, (
        "the env-merging resource factory reads ambient resource variables; "
        "the bootstrap must build the resource from a fixed attribute dict"
    )
    assert re.search(r"Resource\(\s*expected_resource\s*\)", source), (
        "the provider resource must be the exact fixed attribute dict that "
        "the fail-closed validator checks against"
    )


def test_no_client_controlled_route_fallback() -> None:
    source = _read(BOOTSTRAP)
    assert "/_unmatched" in source, (
        "unresolved routes must map to the fixed /_unmatched label so a "
        "client-controlled path segment is never exported"
    )
    assert "url.path.split" not in source, (
        "the route label must never be derived from the raw request path"
    )


def test_bootstrap_uses_raw_asgi_middleware() -> None:
    source = _read(BOOTSTRAP)
    tree = ast.parse(source)
    uses_http_decorator = False
    uses_base_http_middleware = False
    registers_raw_middleware = False

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            uses_base_http_middleware |= any(
                alias.name == "BaseHTTPMiddleware" for alias in node.names
            )
        if isinstance(node, (ast.Name, ast.Attribute)):
            uses_base_http_middleware |= (
                getattr(node, "id", None) == "BaseHTTPMiddleware"
                or getattr(node, "attr", None) == "BaseHTTPMiddleware"
            )
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr == "middleware" and node.args:
            uses_http_decorator |= (
                isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "http"
            )
        if node.func.attr == "add_middleware" and node.args:
            registers_raw_middleware |= (
                isinstance(node.args[0], ast.Name)
                and node.args[0].id == "_GatewayOtelMiddleware"
            )

    assert not uses_http_decorator, (
        "FastAPI's HTTP decorator installs BaseHTTPMiddleware and changes "
        "exception, cancellation, and streaming behavior"
    )
    assert not uses_base_http_middleware, (
        "gateway telemetry must remain a raw ASGI middleware"
    )
    assert registers_raw_middleware


def test_batch_processor_limits_are_explicit() -> None:
    source = _read(BOOTSTRAP)
    for argument in (
        "max_queue_size=_BATCH_MAX_QUEUE_SIZE",
        "schedule_delay_millis=_BATCH_SCHEDULE_DELAY_MILLIS",
        "max_export_batch_size=_BATCH_MAX_EXPORT_BATCH_SIZE",
        "export_timeout_millis=_BATCH_EXPORT_TIMEOUT_MILLIS",
    ):
        assert argument in source, (
            "BatchSpanProcessor must not inherit ambient process settings: "
            f"missing {argument}"
        )


def test_arena_identity_and_scopes_are_constants() -> None:
    source = _read(BOOTSTRAP)
    assert re.search(r'^ARENA_SERVICE_NAME = "leadpoet-arena"$', source, re.M), (
        "the Arena sidecar is a second emitting service and must carry its "
        "own fixed identity — never the gateway's, and never an env value"
    )
    for constant in ('ARENA_HTTP_SCOPE = "arena.http"', 'ARENA_TASK_SCOPE = "arena.task"'):
        assert constant in source, f"missing fixed scope constant: {constant}"
    assert re.search(r"Resource\(\s*expected_resource\s*\)", source), (
        "both emitters must build the resource from a fixed attribute dict"
    )


def test_arena_stage_vocabulary_is_frozen_and_literal() -> None:
    """A stage label must be a literal from a closed set, never computed.

    A formatted stage name would be a channel out of the process, which is
    exactly what the fail-closed envelope exists to prevent.
    """
    tree = ast.parse(_read(BOOTSTRAP))
    stages = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "ARENA_TASK_STAGES" not in targets:
            continue
        call = node.value
        assert isinstance(call, ast.Call) and getattr(call.func, "id", "") == "frozenset", (
            "the stage vocabulary must be a frozenset literal"
        )
        stages = call.args[0]
    assert stages is not None, "ARENA_TASK_STAGES must exist"
    assert isinstance(stages, ast.Set), "the stage vocabulary must be a set literal"
    for element in stages.elts:
        assert isinstance(element, ast.Constant) and isinstance(element.value, str), (
            "every stage name must be a string literal, never a computed value"
        )


def test_arena_pipeline_seam_cannot_acquire_an_exporter() -> None:
    """``lab_arena`` records through a seam; it never owns a destination."""
    source = _read("lab_arena/telemetry.py")
    assert source, "lab_arena/telemetry.py must exist"
    assert "opentelemetry" not in source, (
        "the pipeline seam must stay a plain no-op module — the single "
        "exporter construction site is the gateway bootstrap"
    )
    assert "GATEWAY_OTEL" not in source, (
        "the seam must not read the telemetry destination"
    )


def _frozen_literal(source: str, name: str) -> list[str]:
    """Return the string literals of ``name = frozenset({...})``, or fail."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if name not in [t.id for t in node.targets if isinstance(t, ast.Name)]:
            continue
        call = node.value
        assert isinstance(call, ast.Call) and getattr(call.func, "id", "") == "frozenset", (
            f"{name} must be a frozenset literal"
        )
        (elements,) = call.args
        assert isinstance(elements, ast.Set), f"{name} must wrap a set literal"
        values = []
        for element in elements.elts:
            assert isinstance(element, ast.Constant) and isinstance(element.value, str), (
                f"every member of {name} must be a string literal"
            )
            values.append(element.value)
        return values
    raise AssertionError(f"{name} must exist in the bootstrap")


def test_arena_deep_capture_vocabularies_are_frozen_and_literal() -> None:
    """Provider, run, and gate labels come from closed literal sets.

    Deep capture widens what the sidecar says, not how freely it may say it.
    Every exported string must still be a literal written in this repo, so a
    provider name, operation id, error code, terminal cause, or gate outcome
    can never carry a value computed from a request.
    """
    source = _read(BOOTSTRAP)
    for constant in (
        'ARENA_PROVIDER_SCOPE = "arena.provider"',
        'ARENA_RUN_SCOPE = "arena.run"',
        'ARENA_REVIEW_SCOPE = "arena.review"',
        'ARENA_GATE_SCOPE = "arena.gate"',
    ):
        assert constant in source, f"missing fixed scope constant: {constant}"
    for name in (
        "ARENA_PROVIDERS",
        "ARENA_PROVIDER_OUTCOMES",
        "ARENA_PROVIDER_ERROR_CODES",
        "ARENA_TERMINAL_CAUSES",
        "ARENA_FAILURE_STAGES",
        "ARENA_FAILURE_ERROR_CLASSES",
        "ARENA_RUN_KINDS",
        "ARENA_GATE_OUTCOMES",
        "ARENA_REVIEW_STATUSES",
        "ARENA_REVIEW_FUNDING_ROUTES",
        "ARENA_REVIEW_ERROR_CODES",
        "ARENA_REVIEW_CATEGORIES",
    ):
        assert _frozen_literal(source, name), f"{name} must not be empty"


def test_bootstrap_vocabularies_match_the_arena_source_of_truth() -> None:
    """The copies in the bootstrap must track the real lab_arena constants.

    The bootstrap stays import-free of ``lab_arena`` so it remains a
    stdlib-plus-OTel module, which means these vocabularies are copies. A copy
    that drifts would silently drop every span carrying the new member, so CI
    compares them instead of trusting the comment.
    """
    from lab_arena import code_review, code_review_policy, contracts

    source = _read(BOOTSTRAP)
    assert set(_frozen_literal(source, "ARENA_PROVIDERS")) == set(
        contracts.PROVIDERS
    ) | {"unknown"}
    assert set(_frozen_literal(source, "ARENA_TERMINAL_CAUSES")) == set(
        contracts.TERMINAL_CAUSES
    )
    assert set(_frozen_literal(source, "ARENA_FAILURE_STAGES")) == set(
        contracts.FAILURE_DIAGNOSTIC_STAGES
    ) | {"-"}
    assert set(_frozen_literal(source, "ARENA_FAILURE_ERROR_CLASSES")) == set(
        contracts.FAILURE_DIAGNOSTIC_ERROR_CLASSES
    ) | {"-"}
    assert set(_frozen_literal(source, "ARENA_REVIEW_ERROR_CODES")) == set(
        code_review_policy.ERROR_CODES
    ) | {"-"}
    assert set(_frozen_literal(source, "ARENA_REVIEW_CATEGORIES")) == set(
        code_review.REVIEW_CATEGORIES
    )


def test_bootstrap_deepline_tool_vocabulary_matches_the_operation_table() -> None:
    """The exported tool names must track ``operations.DEEPLINE_TOOLS``.

    A tool added to the table but not to the bootstrap copy would make the
    exporter drop every span for that tool — the exact calls an operator is
    most likely to be looking for.
    """
    from lab_arena import operations

    assert set(
        _frozen_literal(_read(BOOTSTRAP), "ARENA_DEEPLINE_TOOLS")
    ) == set(operations.DEEPLINE_TOOLS)


def test_arena_error_code_vocabulary_covers_the_operation_table() -> None:
    from lab_arena import operations

    codes = set(_frozen_literal(_read(BOOTSTRAP), "ARENA_PROVIDER_ERROR_CODES"))
    assert set(operations.ERROR_CODES) <= codes, (
        "an operation error code outside the exported vocabulary would drop "
        "the whole provider span, losing the failure it describes"
    )


def test_arena_operation_pairs_are_literal_and_match_the_table() -> None:
    from lab_arena import operations

    tree = ast.parse(_read(BOOTSTRAP))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if "ARENA_OPERATION_PROVIDERS" not in [
            target.id for target in node.targets if isinstance(target, ast.Name)
        ]:
            continue
        assert isinstance(node.value, ast.Dict)
        pairs = {}
        for key, value in zip(node.value.keys, node.value.values):
            assert isinstance(key, ast.Constant) and isinstance(key.value, str)
            assert isinstance(value, ast.Constant) and isinstance(value.value, str)
            pairs[key.value] = value.value
        assert pairs == {
            operation_id: operation.provider
            for operation_id, operation in operations.OPERATIONS.items()
        }
        return
    raise AssertionError("literal Arena operation map missing")


def test_denial_codes_export_only_the_literal_prefix() -> None:
    """``ServiceError.code`` can interpolate an exception message.

    ``"run_result_invalid:%s" % str(exc)[:80]`` and ``"contract:%s"`` both put
    arbitrary text after a colon. Only the literal prefix may ever be
    exported, so the recorder must split on the first colon.
    """
    source = _read(BOOTSTRAP)
    assert 'raw.split(":", 1)[0]' in source, (
        "the denial recorder must keep only the prefix before the first colon"
    )
    assert "_ARENA_DENIAL_RE" in source, (
        "the denial prefix must still be shape-checked against a frozen regex"
    )
    assert _frozen_literal(source, "ARENA_DENIAL_CODES"), (
        "the denial prefix must also belong to a literal vocabulary"
    )


def test_literal_service_denial_codes_remain_exportable() -> None:
    allowed = set(_frozen_literal(_read(BOOTSTRAP), "ARENA_DENIAL_CODES"))
    tree = ast.parse(_read("lab_arena/service.py"))
    required = {"contract", "arena_store_unavailable"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name) or node.func.id != "ServiceError":
            continue
        if not node.args:
            continue
        first = node.args[0]
        if isinstance(first, ast.BinOp) and isinstance(first.op, ast.Mod):
            first = first.left
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            prefix = first.value.split(":", 1)[0]
            if re.fullmatch(r"[a-z][a-z0-9_]{0,47}", prefix):
                required.add(prefix)
    assert required <= allowed


def _reported_stage_names() -> dict[str, str]:
    """Every literal stage name ``lab_arena`` reports, mapped to its file."""
    reported: dict[str, str] = {}
    for path in sorted(Path(REPO_ROOT, "lab_arena").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr not in ("stage", "record"):
                continue
            owner = func.value
            if not isinstance(owner, ast.Name) or owner.id != "telemetry":
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                reported.setdefault(first.value, str(path.relative_to(REPO_ROOT)))
    return reported


def test_every_reported_stage_name_is_admitted_by_the_exporter() -> None:
    """A stage the pipeline reports but the allowlist omits is dropped SILENTLY.

    ``telemetry.stage``/``telemetry.record`` never raise, and the exporter
    drops an unknown ``arena.stage`` whole, so the only symptom is a span that
    never appears. ``review_route_preflight`` ran on every driver tick from
    2026-11-19 and exported nothing for the whole of that time. Pair this with
    ``test_recorded_stage_names_match_the_pipeline_seam``, which walks the set
    in the other direction.
    """
    from gateway.observability.otel_bootstrap import ARENA_TASK_STAGES

    missing = {
        stage: path
        for stage, path in _reported_stage_names().items()
        if stage not in ARENA_TASK_STAGES
    }
    assert not missing, (
        "lab_arena reports stage names the exporter drops whole: %s — add each "
        "to ARENA_TASK_STAGES or stop reporting it" % sorted(missing.items())
    )
