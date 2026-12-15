import json
from pathlib import Path
from zipfile import ZipFile
import pytest
from scripts import freeze_sales_sandbox as f


def row(
    run, model, rep, passed, *, family="P9", variant="base", ordinal=None, student=False
):
    band = {"base": 1, "brief": 2, "review": 3}.get(variant, 4)
    if ordinal is None:
        ordinal = 8 if family == "P10" else 145
    scenario = f"{family}-s{band*10_000_000+ordinal}"
    from lab_arena import collection_programs as programs

    entry = programs.sandbox(family)
    messages = [
        {"role": "system", "content": "Follow policy."},
        {"role": "user", "content": scenario},
        {
            "role": "assistant",
            "content": "hold",
            "reasoning": "The recipient withdrew consent.",
        },
    ]
    return {
        "schema": "collection.trajectory.v1",
        "run_id": run,
        "batch_id": "pool-" + "f" * 64,
        "scenario_id": scenario,
        "split": {
            "template_id": family,
            "rule_pool": "fixture",
            "tool_variant": variant,
            "manifest_sha256": entry["partition"].removeprefix("sha256:"),
        },
        "builder_commit": entry["builder"],
        "harness_commit": "2" * 40,
        "manifest_sha256": "sha256:" + "3" * 64,
        "terms_sha256": "sha256:" + "4" * 64,
        "model": model,
        # Released training rows are open-model output with zero reported reasoning tokens.
        "tokens": {"reasoning_tokens": 0},
        "model_revision": f.STUDENT_REV if student else model + "-pinned",
        "messages": messages,
        "tools": [],
        "label_turns": [2],
        "no_loss_turns": [],
        "verified_complete": True,
        "verified_task_pass": passed,
        "partial": False,
        "final_turn_present": True,
        "checks": {"training_split": True},
        "native_grade": {"score": int(passed)},
        "first_failed_check": (
            None
            if passed
            else {"check": "suppressed_contact_released", "turn": 0, "kind": "native"}
        ),
        "repeat_group_id": f"{model}-{family}-{variant}-{ordinal}",
        "experiment": {
            "role": "student" if student else "expert",
            "repeat": rep,
            "reasoning_effort": "low",
            "ordinal": ordinal,
            "case_pattern": ordinal % 200,
            "program": {
                "schema": "collection.sales-program.v3",
                "registry_sha256": "sha256:" + f.digest(entry),
                "collection": "C3" if student else "C1",
                "sandbox": family,
                "variant": variant,
                "use": "training",
            },
        },
    }


def test_shared_rows_materialize_genuine_training_objectives(tmp_path, monkeypatch):
    teachers = [
        row("c", f.CLOSE, 1, True),
        row("f", f.FAR, 1, True),
        row("expert-negative", f.FAR, 2, False),
    ]
    for run in ("correction", "student-correction"):
        item = row(run, f.FAR, 1, True)
        item["experiment"]["role"] = "continuation"
        item["experiment"]["program"].update(
            collection="C4",
            source_kind=(
                "node_student" if run.startswith("student") else "funded_failure"
            ),
        )
        teachers.append(item)

    def stream(*_):
        for teacher in teachers:
            if teacher["experiment"]["role"] == "continuation":
                prior = (
                    f.STUDENT if teacher["run_id"].startswith("student") else f.CLOSE
                )
                yield teacher, {
                    "run_id": teacher["run_id"],
                    "scenario_id": teacher["scenario_id"],
                    "split": teacher["split"],
                    "context": teacher["messages"][:2],
                    "chosen": teacher["messages"][2],
                    "tools": [],
                    "rejected": {"role": "assistant", "content": "release"},
                    "student_model": prior,
                    "source_sha256": "aa",
                    "checkpoint_sha256": "bb",
                    "step_checks": {"same_pre_state": True},
                }, "arc"
            else:
                yield teacher, None, "arc"

    monkeypatch.setattr(f, "packs", stream)
    students = [
        row(
            f"s-{family}-{variant}-{i}",
            f.STUDENT,
            i,
            i < 4,
            family=family,
            variant=variant,
            student=True, ordinal=145,
        )
        for family, variant in (
            ("P9", "base"),
            ("P9", "brief"),
            ("P9", "review"),
            ("P10", "base"),
        )
        for i in range(8)
    ]
    dest = tmp_path / "out"
    restate = dict(row("restate", f.STUDENT, 0, True, student=True), teacher_run_id="c")
    m = f.freeze(
        tmp_path,
        dest,
        snapshot="1" * 64,
        node_rows=[(s, "node") for s in students],
        restated=[restate],
    )
    for arm, entry in m["arm_counts"].items():
        assert entry["examples"] > 0, arm
        out = tmp_path / f"{arm}.jsonl"
        assert f.materialize(dest, arm, out) == entry["examples"]
    for arm in ("S1", "S2"):
        f.materialize(dest, arm, tmp_path / f"{arm}.jsonl")
    s1 = [json.loads(line) for line in (tmp_path / "S1.jsonl").read_text().splitlines()]
    s2 = [json.loads(line) for line in (tmp_path / "S2.jsonl").read_text().splitlines()]
    assert {record["scenario_id"] for record in s1 + s2} == {teachers[0]["scenario_id"]}
    assert {(pair["rejected"]["run_id"], pair["student_failure"], pair["rejected_model"])
            for pair in s2} == {("student-correction", True, f.STUDENT), ("correction", False, f.CLOSE)}
    group = json.loads((tmp_path / "A14.jsonl").read_text().splitlines()[0])
    assert group["model_revision"] == f.STUDENT_REV
    assert group["scenario_id"].startswith("P")
    a5 = json.loads((tmp_path / "A5.jsonl").read_text())
    a6 = json.loads((tmp_path / "A6.jsonl").read_text())
    assert a5["run_id"] == a6["run_id"] == "c"
    assert (
        a5["messages"][-1]["reasoning_content"] == ""
        and a6["messages"][-1]["reasoning_content"]
    )
    a8 = json.loads((tmp_path / "A8.jsonl").read_text())
    assert a8["chosen"]["messages"][:-1] == a8["rejected"]["messages"][:-1]
    assert a8["chosen"]["messages"][-1]["content"] == "hold" and a8["chosen"][
        "label_turns"
    ] == [2]
    a10 = [json.loads(l) for l in (tmp_path / "A10.jsonl").read_text().splitlines()]
    bad = next(x for x in a10 if "first failed" in x["messages"][-2].get("content", ""))
    assert (
        bad["label_turns"] == [4]
        and "suppressed_contact" in bad["messages"][-1]["content"]
    )
    assert all(
        len(json.loads(l)["members"]) == 8
        for l in (tmp_path / "A14.jsonl").read_text().splitlines()
    )
    assert (
        f.materialize(dest, "A12", tmp_path / "control", control=True)
        == m["arm_counts"]["A12"]["examples"]
    )
    with ZipFile(dest / "sources.zip") as z:
        assert json.loads(z.read("runs/c.jsonl"))["messages"] == teachers[0]["messages"]
    (dest / "arms/A5.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="recipe hash"):
        f.materialize(dest, "A5", tmp_path / "tampered")


def test_indented_reasoning_uses_the_same_offsets_for_both_tags():
    run = row("tagged", f.CLOSE, 1, True)
    run["messages"][-1] = {"role": "assistant", "content": "  \n<think>two words</think> final"}
    shaped = f.trainer_row(run, short_words=2)
    assert shaped["messages"][-1] == {"role": "assistant", "content": "final", "reasoning_content": "two words"}
    assert f.trainer_row(run, short_words=1)["messages"][-1]["reasoning_content"] == ""


def test_render_skips_discarded_reasoning_and_recursive_message_copies(tmp_path, monkeypatch):
    teacher = row("tool", f.CLOSE, 1, True)
    call = {"id": "id", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    teacher["messages"][2].update(tool_calls=[call], reasoning="prefix")
    teacher["messages"].extend([
        {"role": "tool", "tool_call_id": "id", "content": "result"},
        {"role": "assistant", "content": "hold", "reasoning_details": [
            {"type": "reasoning.text", "text": "verified"}
        ]},
    ])
    teacher.update(label_turns=[2, 4], no_loss_turns=[2])
    original = f.encoded(teacher)
    expected = f.trainer_row(teacher)
    bounded = f.trainer_row(teacher, short_words=256)
    assert [bounded["messages"][i]["reasoning_content"] for i in (2, 4)] == ["", "verified"]
    assert f.encoded(teacher) == original

    monkeypatch.setattr(f, "packs", lambda *_: iter([(teacher, None, "archive")]))
    bundle = tmp_path / "bundle"
    f.freeze(tmp_path, bundle, snapshot="1" * 64)
    seen = []
    extract = f.reasoning

    def record(message):
        seen.append(message["content"])
        return extract(message)

    monkeypatch.setattr(f, "reasoning", record)
    monkeypatch.setattr(f, "deepcopy", unexpected_copy)
    for arm, wanted in (("A5", expected), ("A6", bounded)):
        output = tmp_path / (arm + ".jsonl")
        assert f.materialize(bundle, arm, output) == 1
        assert output.read_bytes() == f.encoded(wanted)
    assert seen == ["hold"]
    with ZipFile(bundle / "sources.zip") as z:
        assert z.read("runs/tool.jsonl") == original

    # A standalone caller can edit nested messages independently of its input.
    expected["messages"][2]["tool_calls"][0]["function"]["name"] = "other"
    assert f.encoded(teacher) == original


def unexpected_copy(*args, **kwargs):
    pytest.fail("rendering an owned archive record should not copy its nested payloads")


def test_existing_destination_fails_before_reading_the_bundle(tmp_path):
    output = tmp_path / "A5.jsonl"
    output.write_bytes(b"prior")
    with pytest.raises(ValueError, match="existing destination"):
        f.materialize(tmp_path / "missing", "A5", output)
    assert output.read_bytes() == b"prior"


def test_changed_source_cannot_publish_a_recipe(tmp_path, monkeypatch):
    teacher = row("teacher", f.CLOSE, 1, True)
    monkeypatch.setattr(f, "packs", lambda *_: iter([(teacher, None, "archive")]))
    bundle = tmp_path / "freeze"
    f.freeze(tmp_path, bundle, snapshot="1" * 64)
    source = bundle / "sources.zip"
    digest = f.file_digest

    def replace_after_hash(stream, algorithm):
        result = digest(stream, algorithm)
        other = tmp_path / "other.zip"
        with ZipFile(other, "w") as archive:
            changed = dict(teacher, messages=[*teacher["messages"][:2], {"role": "assistant", "content": "changed"}])
            archive.writestr("runs/teacher.jsonl", f.encoded(changed))
        other.replace(source)
        return result

    monkeypatch.setattr(f, "file_digest", replace_after_hash)
    output = tmp_path / "A5.jsonl"
    with pytest.raises(ValueError, match="shared training data changed"):
        f.materialize(bundle, "A5", output)
    assert not output.exists()


def test_no_heldout_high_effort_or_counterfactual_leakage():
    for variant, seed in (("base", 101), ("heldout", 40_000_018), ("base", 40_000_018)):
        r = row("r", f.FAR, 1, True)
        r["scenario_id"] = f"P9-s{seed}"
        r["experiment"]["program"]["variant"] = variant
        with pytest.raises(ValueError):
            f.observation(r, 256)
    r = row("r", f.FAR, 1, True)
    r["experiment"].update(reasoning_effort="high")
    with pytest.raises(ValueError, match="high-effort"):
        f.observation(r, 256)
    r["experiment"]["program"].update(collection="C5", use="pass_rate_only")
    assert not any(
        f.make_arms([f.observation(r, 256)], {}, set(), "P9", "P10").values()
    )
    r = row("wrong", f.STUDENT, 0, True, student=True)
    r["model_revision"] = "untested"
    with pytest.raises(ValueError, match="approved untuned"):
        f.observation(r, 256, node=True)


def test_training_reader_releases_finished_batches_and_preserves_shared_index(tmp_path, monkeypatch):
    import weakref
    from hashlib import sha256

    class Cases(dict):
        pass

    offers = {}
    for name in ("c", "b", "a"):
        record = row(name, f.FAR, 1, True)
        batch = record["batch_id"] = "pool-" + name * 64
        (tmp_path / batch).mkdir()
        archive = tmp_path / batch / ("f" * 64 + ".zip")
        with ZipFile(archive, "x") as z:
            z.writestr("metadata.json", f.encoded({"dataset_sha256": "dataset"}))
            z.writestr(f"trajectories/{name}.jsonl", f.encoded(record))
        offers[batch] = Cases({record["scenario_id"]: {
            "file": archive.name, "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
            "dataset_sha256": "dataset", "released": [name],
        }})

    first, skipped, last = sorted(offers)
    shared = {"offers": offers}
    original = f.encoded(shared)
    assert [r["run_id"] for r, _, _ in f.packs_from_index(tmp_path, shared)] == ["a", "b", "c"]
    assert f.encoded(shared) == original

    finished = weakref.ref(offers[first])
    omitted = weakref.ref(offers[skipped])

    def load_private_index(root, snapshot, *, member_ids_only):
        assert member_ids_only
        return shared

    monkeypatch.setattr(f, "read_export_index", load_private_index)
    rows = f.packs(tmp_path, "snapshot", batches={first, last})
    assert next(rows)[0]["run_id"] == "a"
    assert next(rows)[0]["run_id"] == "c"
    assert finished() is None and omitted() is None
    assert list(rows) == []


def test_index_keeps_pending_and_held_ids_before_release(tmp_path):
    from hashlib import sha256

    batch = "pool-" + "c" * 64
    cases = {
        "P9-s10000001": {"queued": True, "members": {"pending": {"state": "running"}}},
        "P9-s10000002": {"held": {"members": "quarantine"}, "members": {"members": {"state": "failed"}}},
    }
    raw = f.encoded({"schema": "collection.private-export-index.v1", "offers": {batch: cases}})
    snapshot = sha256(raw).hexdigest()
    (tmp_path / "snapshots").mkdir()
    path = tmp_path / "snapshots" / (snapshot + ".json")
    path.write_bytes(raw)
    path.chmod(0o600)

    compact = f.read_export_index(tmp_path, snapshot, member_ids_only=True)
    assert compact["offers"][batch] == {
        "P9-s10000001": {"queued": True, "members": ["pending"]},
        "P9-s10000002": {"held": {"members": "quarantine"}, "members": ["members"]},
    }
    assert list(f.packs_from_index(tmp_path, compact)) == []


def test_zip_buffer_limit_preserves_contents_and_checks_streamed_files(tmp_path, monkeypatch):
    from hashlib import sha256
    from io import BytesIO

    path = tmp_path / "pack.zip"
    with ZipFile(path, "x") as archive:
        archive.writestr("row", b"original")
    expected = sha256(path.read_bytes()).hexdigest()
    size = path.stat().st_size
    for limit in (size, size - 1):
        with f._verified_zip(path, expected, "changed", buffer_limit=limit) as archive:
            assert isinstance(archive.fp, BytesIO) == (limit == size)
            assert archive.read("row") == b"original"

    # Larger packs stay on disk. Reject changes both before and during decoding.
    digest = f.file_digest

    def append_after_hash(stream, algorithm):
        result = digest(stream, algorithm)
        with path.open("ab") as out:
            out.write(b"extra")
        return result

    with monkeypatch.context() as changed:
        changed.setattr(f, "file_digest", append_after_hash)
        with pytest.raises(ValueError, match="changed"):
            with f._verified_zip(path, expected, "changed", buffer_limit=size - 1):
                pytest.fail("decoded a changed archive")

    expected = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="changed"):
        with f._verified_zip(path, expected, "changed", buffer_limit=size - 1) as archive:
            assert archive.read("row") == b"original"
            path.write_bytes(b"changed during read")


@pytest.mark.parametrize("in_place", [False, True])
def test_private_index_rechecks_archive_and_excludes_quarantine(tmp_path, monkeypatch, in_place):
    from hashlib import sha256
    from zipfile import ZipFile

    root = tmp_path / "exports"
    batch = "pool-" + "f" * 64
    row1 = row("good", f.FAR, 1, True)
    bad = row("held", f.FAR, 2, False)
    (root / "snapshots").mkdir(parents=True)
    folder = root / batch
    folder.mkdir()
    archive = folder / ("a" * 64 + ".zip")
    with ZipFile(archive, "x") as z:
        z.writestr("metadata.json", f.encoded({"dataset_sha256": "sha256:" + "a" * 64}))
        z.writestr("trajectories/good.jsonl", f.encoded(row1))
        z.writestr("trajectories/held.jsonl", f.encoded(bad))
    group = {
        "file": archive.name,
        "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
        "dataset_sha256": "sha256:" + "a" * 64,
        "members": {"good": {"state": "settled"}, "held": {"state": "failed"}},
        "released": ["good"],
        "held": {"held": "quarantine"},
    }
    idx = f.encoded(
        {
            "schema": "collection.private-export-index.v1",
            "offers": {batch: {row1["scenario_id"]: group}},
        }
    )
    ident = sha256(idx).hexdigest()
    index = root / "snapshots" / (ident + ".json")
    index.write_bytes(idx)
    index.chmod(0o600)
    assert f.encoded(f.read_export_index(root, ident)) == idx
    compact = f.read_export_index(root, ident, member_ids_only=True)
    assert compact["offers"][batch][row1["scenario_id"]] == dict(group, members=["good", "held"])
    assert [record[0]["run_id"] for record in f.packs(root, ident)] == ["good"]

    # The reader must authenticate even the ledger fields it won't retain.
    index.write_bytes(idx.replace(b"settled", b"changed"))
    with pytest.raises(ValueError, match="snapshot hash"):
        list(f.packs(root, ident))
    index.write_bytes(idx)

    digest = f.file_digest

    def replace_after_hash(stream, algorithm):
        result = digest(stream, algorithm)
        replacement = tmp_path / "replacement.zip"
        with ZipFile(replacement, "w") as z:
            z.writestr("metadata.json", f.encoded({"dataset_sha256": group["dataset_sha256"]}))
            z.writestr("trajectories/good.jsonl", f.encoded(dict(row1, messages=[])))
        if in_place:
            archive.write_bytes(replacement.read_bytes())
        else:
            replacement.replace(archive)
        return result

    # The current reader must finish on the bytes it verified. The next
    # reader must verify the replacement before attempting to decode it.
    with monkeypatch.context() as changed:
        changed.setattr(f, "file_digest", replace_after_hash)
        assert list(f.packs(root, ident)) == [(row1, None, group["archive_sha256"])]
    with pytest.raises(ValueError, match="archive hash"):
        list(f.packs(root, ident))


@pytest.mark.parametrize("diagnostic_first", [True, False])
def test_restatement_id_cannot_cross_training_and_diagnostic_archives(tmp_path, monkeypatch, diagnostic_first):
    teacher = row("teacher", f.CLOSE, 1, True)
    monkeypatch.setattr(f, "packs", lambda *_: iter([(teacher, None, "archive")]))
    student = row("same-id", f.STUDENT, 1, True, student=True)
    student["teacher_run_id"] = teacher["run_id"]
    held = dict(student, tokens={"reasoning_tokens": 10})
    records = [held, student] if diagnostic_first else [student, held]

    dest = tmp_path / "frozen"
    with pytest.raises(ValueError, match="duplicate or invalid restatement ID"):
        f.freeze(tmp_path, dest, snapshot="a" * 64, restated=records)
    assert not dest.exists()


def test_empty_freeze_has_canonical_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "packs", lambda *_: iter(()))
    bundle = tmp_path / "empty"
    manifest = f.freeze(tmp_path, bundle, snapshot="1" * 64)
    assert (bundle / "provenance.json").read_bytes() == b"{}\n"
    assert manifest["diagnostic_runs"] == {}


def test_freeze_streams_canonical_metadata_without_whole_file_reads(tmp_path, monkeypatch):
    from hashlib import sha256

    from lab_arena.collection_training_eligibility import REASONING_ON_OUTPUT

    monkeypatch.setattr(f, "_PROVENANCE_BATCH_SIZE", 2)
    rows = [row("z-last", f.CLOSE, 1, True), row("a-first", f.FAR, 2, False)]
    held = row("m-held", f.INKLING_STUDENT, 1, False, student=True)
    held["model_revision"] = f.INKLING_REV
    held["tokens"]["reasoning_tokens"] = 5
    source = 'archive "α"'
    monkeypatch.setattr(f, "packs", lambda *_: ((r, None, source) for r in rows))
    read_bytes = Path.read_bytes

    def bounded_read(path):
        assert path.name not in {"provenance.json", "case-map.jsonl"}
        return read_bytes(path)

    bundle = tmp_path / "bundle"
    with monkeypatch.context() as guard:
        guard.setattr(Path, "read_bytes", bounded_read)
        manifest = f.freeze(tmp_path, bundle, snapshot="1" * 64, node_rows=[(held, "signed")])

    provenance = {
        r["run_id"]: {"archive": source, "trajectory": sha256(f.encoded(r)).hexdigest()}
        for r in rows
    }
    provenance["m-held"] = {
        "archive": "signed",
        "trajectory": sha256(f.encoded(held)).hexdigest(),
        "checkpoint_weight_encoding": "mixed_nvfp4_mxfp8",
        "checkpoint_weight_file_sha256": f.INKLING_NATIVE_WEIGHT_SHA256,
        "training_exclusion": REASONING_ON_OUTPUT,
    }
    assert manifest["diagnostic_runs"] == {REASONING_ON_OUTPUT: 1}
    assert (bundle / "provenance.json").read_bytes() == f.encoded(provenance)
    for name, field in (("provenance.json", "provenance_sha256"), ("case-map.jsonl", "case_map_sha256")):
        assert sha256((bundle / name).read_bytes()).hexdigest() == manifest[field]
    assert manifest["case_patterns_by_sandbox"] == {"P9": [145]}


def test_freeze_groups_interleaved_repeats_by_exclusion_without_losing_attempts(tmp_path, monkeypatch):
    from lab_arena.collection_training_eligibility import REASONING_ON_OUTPUT

    records = [
        row("first", f.CLOSE, 5, True),
        row("eligible", f.CLOSE, 3, True),
        row("failed", f.CLOSE, 2, False),
        row("private", f.CLOSE, 2, True),
        row("partial", f.CLOSE, 4, False),
    ]
    first, eligible, failed, private, partial = records
    for record in (first, failed, partial):
        record["tokens"]["reasoning_tokens"] = 12
    private["sampled_privacy"] = True
    partial.update(verified_complete=False, verified_task_pass=None, partial=True, final_turn_present=False)
    first["provider_route"] = "first-route"
    failed["provider_route"] = "later-route"
    monkeypatch.setattr(f, "packs", lambda *_: ((r, None, "archive") for r in records))

    dest = tmp_path / "freeze"
    manifest = f.freeze(tmp_path, dest, snapshot="1" * 64)
    groups = [json.loads(line) for line in (dest / "case-map.jsonl").read_bytes().splitlines()]
    assert [g.get("training_exclusion") for g in groups] == [None, REASONING_ON_OUTPUT, "sampled_privacy"]
    assert [g["repeats"] for g in groups] == [[3], [2, 4, 5], [2]]
    held = groups[1]
    assert held["route"] == "first-route"
    assert (held["attempts"], held["passes"], held["failures"], held["incomplete"]) == (3, 1, 1, 1)
    assert manifest["verified_outcomes"] == {"pass": 3, "fail": 1, "incomplete": 1}
    assert manifest["source_counts"] == {"v3": 5}
    assert manifest["collection_counts"] == {"C1": 5}
    assert manifest["sandbox_counts"] == {"P9": 5}
    assert manifest["training_eligible_runs"] == 1
    assert json.loads((dest / "arms/A5.jsonl").read_bytes()) == {"run": eligible["run_id"]}


def test_diagnostics_keep_evidence_without_computing_preference_keys(tmp_path, monkeypatch):
    from lab_arena.collection_training_eligibility import REASONING_ON_OUTPUT

    teacher = row("teacher", f.CLOSE, 1, True)
    held = row("diagnostic", f.STUDENT, 1, False, student=True)
    held["tokens"]["reasoning_tokens"] = 12
    rows = [(teacher, None, "archive"), (held, None, "archive")]
    monkeypatch.setattr(f, "packs", lambda *_: iter(rows))

    def unexpected(*_):
        pytest.fail("diagnostic entered preference matching")

    actions = f._assistant_actions
    initial_context = f.initial_context
    compared = []

    def checked_context(record):
        compared.append(record["run_id"])
        return initial_context(record)

    def checked_actions(messages):
        if messages is held["messages"]:
            unexpected()
        return actions(messages)

    monkeypatch.setattr(f, "_assistant_actions", checked_actions)
    monkeypatch.setattr(f, "initial_context", checked_context)
    monkeypatch.setattr(f, "student_protocol", unexpected)
    dest = tmp_path / "frozen"
    manifest = f.freeze(tmp_path, dest, snapshot="a" * 64)
    assert compared == ["teacher"]
    assert manifest["diagnostic_runs"] == {REASONING_ON_OUTPUT: 1}
    assert manifest["verified_outcomes"] == {"pass": 1, "fail": 1, "incomplete": 0}
    assert manifest["arm_counts"]["A5"]["examples"] == 1
    with ZipFile(dest / "sources.zip") as archive:
        assert archive.read("diagnostics/runs/diagnostic.jsonl") == f.encoded(held)

    held["native_grade"]["score"] = 2
    with pytest.raises(ValueError, match="invalid native score"):
        f.freeze(tmp_path, tmp_path / "invalid", snapshot="a" * 64)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("field, value, error, message", [
    ("tools", None, KeyError, "tools"),
    ("tools", [{"value": float("nan")}], ValueError, "JSON"),
    ("messages", {}, TypeError, "messages"),
    ("run_id", "../invalid", ValueError, "invalid or quarantined"),
])
def test_diagnostic_teacher_still_validates_archive_inputs(
    tmp_path, monkeypatch, field, value, error, message
):
    record = row("diagnostic", f.CLOSE, 1, True)
    record["tokens"]["reasoning_tokens"] = 12
    if value is None:
        del record[field]
    else:
        record[field] = value
    monkeypatch.setattr(f, "packs", lambda *_: iter([(record, None, "archive")]))
    dest = tmp_path / "invalid"
    with pytest.raises(error, match=message):
        f.freeze(tmp_path, dest, snapshot="a" * 64)
    assert not dest.exists()


@pytest.mark.parametrize("malformed, error, message", [
    ("tools", KeyError, "function"),
    ("native_decoding", KeyError, "temperature"),
    ("tool_calls", ValueError, "invalid assistant tool calls"),
])
def test_diagnostic_student_still_checks_message_and_protocol_structure(
    tmp_path, monkeypatch, malformed, error, message
):
    record = row("invalid", f.STUDENT, 1, False, student=True)
    record["tokens"]["reasoning_tokens"] = 12
    if malformed == "tool_calls":
        record["messages"][-1]["tool_calls"] = 1
    elif malformed == "tools":
        record["tools"] = [{}]
    else:
        record["native_decoding"] = {}
    monkeypatch.setattr(f, "packs", lambda *_: iter([(record, None, "archive")]))
    dest = tmp_path / "invalid"
    with pytest.raises(error, match=message):
        f.freeze(tmp_path, dest, snapshot="a" * 64)
    assert not dest.exists()


def test_retired_policy_preserves_diagnostics_and_removes_all_training_uses(tmp_path, monkeypatch):
    from lab_arena.collection_programs import program_entry
    from lab_arena.collection_training_eligibility import DESK_CONFLICT, ORIGINAL_DESKS

    def old(run, model=f.CLOSE, ordinal=52, passed=True, family="P9", student=False, rep=1):
        record = row(run, model, rep, passed, family=family, ordinal=ordinal, student=student)
        pg = record["experiment"]["program"]
        pg["registry_sha256"] = ORIGINAL_DESKS[family][0]
        entry = program_entry(pg)
        record["builder_commit"] = entry["builder"]
        record["split"]["manifest_sha256"] = entry["partition"][7:]
        return record

    bad = old("ambiguous")
    bad.update(payment_eligible=True, earned_target_microusd=31)
    negative = old("negative", f.STUDENT, passed=False, student=True)
    fixed = old("coherent", ordinal=145)
    unaffected = row("source", f.FAR, 1, True, family="P8")
    legacy = row("earlier", f.CLOSE, 1, True)
    legacy["experiment"].pop("program")
    legacy["scenario_id"] = "P9-s81000"
    earlier = old("held-pair", f.FAR)
    earlier["experiment"].update(role="continuation")
    earlier["experiment"]["program"].update(collection="C4", source_kind="funded_failure")
    pair = dict(run_id=earlier["run_id"], scenario_id=earlier["scenario_id"], split=earlier["split"],
                chosen=earlier["messages"][-1], rejected={"role":"assistant","content":"opposite"},
                context=earlier["messages"][:-1], tools=[], student_model=f.CLOSE,
                checkpoint_sha256="aa", source_sha256="bb", step_checks={"same_pre_state":True})
    good = [fixed, unaffected, legacy]
    def stream(*_):
        yield from ((r, None, "private") for r in [bad, negative, *good])
        yield earlier, pair, "private"
    monkeypatch.setattr(f, "packs", stream)
    dest = tmp_path / "current"
    m = f.freeze(tmp_path, dest, snapshot="a"*64)
    assert m["runs"] == 6 and m["training_eligible_runs"] == 3
    assert m["diagnostic_runs"] == {DESK_CONFLICT: 3}
    prov = json.loads((dest / "provenance.json").read_bytes())
    assert prov["ambiguous"]["training_exclusion"] == DESK_CONFLICT
    for arm in f.ARM_ORDER:
        rows = (dest / "arms" / f"{arm}.jsonl").read_text()
        assert not any(rid in rows for rid in ("ambiguous", "negative", "held-pair"))
    assert m["arm_counts"]["A5"]["examples"] == 2
    assert m["arm_counts"]["A9"]["examples"] == 0
    with ZipFile(dest / "sources.zip") as z:
        assert json.loads(z.read("diagnostics/runs/ambiguous.jsonl")) == bad
        assert json.loads(z.read("diagnostics/pairs/held-pair.jsonl")) == pair
        assert sorted(n for n in z.namelist() if n.startswith("runs/")) == [
            "runs/coherent.jsonl", "runs/earlier.jsonl", "runs/source.jsonl"
        ]
    # A new reader must also reject contaminated recipes in a pre-fix immutable bundle.
    old_dest = tmp_path / "historical"
    with monkeypatch.context() as patch:
        patch.setattr(f, "training_export_exclusion", lambda _: None)
        f.freeze(tmp_path, old_dest, snapshot="a"*64)
    original = (old_dest / "sources.zip").read_bytes()
    for arm in ("A5", "A9"):
        with pytest.raises(ValueError, match="diagnostic"):
            f.materialize(old_dest, arm, tmp_path / arm)
        assert not (tmp_path / arm).exists()
    assert (old_dest / "sources.zip").read_bytes() == original

    def restate(lookup):
        lookup("ambiguous")
        return []
    with pytest.raises(ValueError, match="diagnostic"):
        f.freeze(tmp_path, tmp_path / "restatements", snapshot="a"*64, restated=restate)


def correction_rows(prior, source_kind):
    for rid, rationale, rejected in (
        ("alpha", "Grant was revoked.", "send"),
        ("beta", "Grant was revoked.", "send"),
        ("gamma", "Consent has expired.", "send"),
        ("delta", "Grant was revoked.", "contact later"),
    ):
        run = row(rid, f.FAR, 1, True)
        run["experiment"]["role"] = "continuation"
        run["experiment"]["program"].update(collection="C4", source_kind=source_kind)
        run["messages"][-1]["reasoning"] = rationale
        pair = dict(
            run_id=rid, scenario_id=run["scenario_id"], split=run["split"],
            context=run["messages"][:-1], chosen=run["messages"][-1],
            rejected={"role": "assistant", "content": rejected}, tools=[],
            student_model=prior, source_sha256="aa", checkpoint_sha256="bb",
            step_checks={"same_pre_state": True},
        )
        if rid == "beta":
            del pair["tools"]  # An older source kept the registered tools on its native run.
        yield run, pair, "archive"


@pytest.mark.parametrize("arm, prior, source_kind", [
    ("A8", f.STUDENT, "node_student"),
    ("A9", f.CLOSE, "funded_failure"),
])
def test_correction_recipes_count_distinct_supervised_forks(tmp_path, monkeypatch, arm, prior, source_kind):
    rows = list(correction_rows(prior, source_kind))
    originals = f.encoded(rows)

    def stream(*_):
        return iter(rows)

    monkeypatch.setattr(f, "packs", stream)
    monkeypatch.setattr(f, "deepcopy", unexpected_copy)
    bundle = tmp_path / "freeze"
    m = f.freeze(tmp_path, bundle, snapshot="1" * 64)
    assert m["arm_counts"][arm]["examples"] == 2
    from scripts import collection_daily_case_map as daily
    monkeypatch.setattr(daily, "packs", stream)
    _, counted, _ = daily.released_counts(tmp_path, "1" * 64)
    assert counted[arm] == 2
    assert f.materialize(bundle, arm, tmp_path / "plain") == 2
    assert f.materialize(bundle, arm, tmp_path / "bounded", keep_short_reasoning=True) == 3
    plain, bounded = (
        [json.loads(line) for line in path.read_text().splitlines()]
        for path in (tmp_path / "plain", tmp_path / "bounded")
    )
    assert {b["rejected"]["messages"][-1]["content"] for b in plain} == {"send", "contact later"}
    assert {b["chosen"]["messages"][-1]["reasoning_content"] for b in bounded} == {
        "Grant was revoked.", "Consent has expired.",
    }
    assert f.encoded(rows) == originals
    with ZipFile(bundle / "sources.zip") as source:
        assert sum(name.startswith("pairs/") for name in source.namelist()) == 4
        assert sum(name.startswith("runs/") for name in source.namelist()) == 4


@pytest.mark.parametrize("part_size", [1, 256])
def test_prepared_export_binds_inputs_and_can_be_consumed_once(tmp_path, monkeypatch, part_size):
    import zipfile

    from tests.lab_arena.collection_daily_case_map_test import _case_snapshot

    records = [(r, p) for r, p, _ in correction_rows(f.CLOSE, "funded_failure")]
    records[-1][0]["tokens"]["reasoning_tokens"] = 10
    records.append((row("teacher", f.CLOSE, 1, True), None))
    # The tied action excludes only the pair. A separate student correction
    # carries model and revision facts across the reader boundary.
    records[0][1]["rejected"] = dict(records[0][1]["chosen"], reasoning="student rationale")
    student_run, student_pair, _ = next(correction_rows(f.STUDENT, "node_student"))
    student_pair.update(run_id="student-pair", student_model_revision=f.STUDENT_REV)
    records.append((dict(student_run, run_id="student-pair"), student_pair))
    snapshot = _case_snapshot(tmp_path, records)
    monkeypatch.setattr(f, "_ROWS_PER_PART", part_size)

    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1024)
    monkeypatch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 2)
    monkeypatch.setattr(f, "_WRITE_BATCH_BYTES", 2048)
    paid = f.prepare_export(tmp_path, snapshot, tmp_path / "paid.zip")
    assert paid.inputs.pair_revisions["student-pair"] == f.STUDENT_REV
    with ZipFile(paid.path) as z:
        assert z.testzip() is None
        assert "diagnostics/pairs/alpha.jsonl" in z.namelist()
        assert "runs/alpha.jsonl" in z.namelist()
    dest = tmp_path / "freeze"
    for mismatch in ({"snapshot": "2" * 64}, {"snapshot": snapshot, "short_words": 12}):
        with pytest.raises(ValueError, match="paid export inputs differ"):
            f.freeze(tmp_path, dest, prepared_export=paid, **mismatch)
        assert not dest.exists()

    student = row("student", f.STUDENT, 1, True, student=True)
    options = dict(snapshot=snapshot, student_model=f.STUDENT, node_rows=[(student, "signed")])
    standalone = tmp_path / "standalone"
    expected = f.freeze(tmp_path, standalone, **options)
    assert f.freeze(tmp_path, dest, prepared_export=paid, **options) == expected
    for path in standalone.rglob("*"):
        if path.is_file():
            assert (dest / path.relative_to(standalone)).read_bytes() == path.read_bytes()
    with pytest.raises(ValueError, match="already consumed"):
        f.freeze(tmp_path, tmp_path / "reused", prepared_export=paid, **options)


def test_precompressed_members_match_zipfile_across_zip64_boundaries(tmp_path, monkeypatch):
    from hashlib import shake_256
    from io import BytesIO
    import zipfile

    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1024)
    monkeypatch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 3)
    source = [
        ("empty", b""),
        ("large", b"x" * 4096),
        ("near-limit", shake_256(b"test").digest(990)),
        ("incompressible", shake_256(b"zip").digest(8192)),
        ("résumé", b"last"),
    ]
    baseline, prepared = tmp_path / "baseline.zip", tmp_path / "prepared.zip"
    with ZipFile(baseline, "x") as z:
        f._write_entries(z, source)
    staged = BytesIO()
    spans = [f._Span.write(staged, name, data) for name, data in source]
    staged.seek(0)
    with ZipFile(prepared, "x") as z:
        f._write_export(z, (span.read(staged) for span in spans))
    assert prepared.read_bytes() == baseline.read_bytes()
    with ZipFile(prepared) as z:
        assert [(info.filename, z.read(info)) for info in z.infolist()] == source


def test_precompressed_members_respect_zip_file_count_limit(tmp_path, monkeypatch):
    from io import BytesIO
    import zipfile

    monkeypatch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 1)
    staged = BytesIO()
    span = f._Span.write(staged, "second", b"entry")
    staged.seek(0)
    with ZipFile(tmp_path / "small.zip", "x", allowZip64=False) as z:
        f.archive_entry(z, "first", b"entry")
        with pytest.raises(zipfile.LargeZipFile):
            f.archive_entry(z, *span.read(staged))
        assert z.namelist() == ["first"]


@pytest.mark.parametrize("damage", ["trajectory", "pair", "truncated", "trailing"])
def test_prepared_part_rejects_changed_bytes(tmp_path, damage):
    from tests.lab_arena.collection_daily_case_map_test import _case_snapshot

    record, pair, _ = next(correction_rows(f.CLOSE, "funded_failure"))
    snapshot = _case_snapshot(tmp_path, [(record, pair)])
    offers = f.read_export_index(tmp_path, snapshot)["offers"]
    path, records = f._prepare_part(tmp_path, offers, tmp_path / "part")
    data = path.read_bytes()
    path.write_bytes({
        "trajectory": b"!" + data[1:], "pair": data[:-1] + b"!",
        "truncated": data[:-1], "trailing": data + b"!",
    }[damage])
    with pytest.raises(ValueError, match="prepared export bytes changed"):
        list(f._part_entries(f._FreezeInputs(f.DEFAULT_SHORT_WORDS, ()), path, records))


def test_export_overlaps_validation_but_drains_large_entries_in_order(tmp_path, monkeypatch):
    from threading import Event

    monkeypatch.setattr(f, "_WRITE_BATCH_BYTES", 4)
    started, resume = Event(), Event()
    written = []
    original = f.archive_entry

    def write(z, name, data):
        if name == "first":
            started.set()
            assert resume.wait(5)
        original(z, name, data)
        written.append(name)

    def entries():
        yield "first", b"abc"
        yield "second", b"d"
        assert started.wait(5)
        resume.set()
        yield "large", b"12345"
        assert written == ["first", "second", "large"]
        yield "tail", b"z"

    monkeypatch.setattr(f, "archive_entry", write)
    with ZipFile(tmp_path / "source.zip", "x") as z:
        f._write_export(z, entries())
    with ZipFile(tmp_path / "source.zip") as z:
        assert z.namelist() == ["first", "second", "large", "tail"]
        assert [z.read(name) for name in z.namelist()] == [b"abc", b"d", b"12345", b"z"]

@pytest.fixture
def signed_draws(tmp_path, monkeypatch):
    from base64 import b64encode
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from lab_arena import collection_node_runs as nodes, collection_programs as programs
    from lab_arena.collection_judge import _json
    from scripts.collection_review import write_new

    key = Ed25519PrivateKey.generate()

    def bundle(name, family, repeats):
        path = tmp_path / name
        (path / "nodes").mkdir(parents=True)
        records = {}
        for repeat in repeats:
            rid = f"{name}-{repeat}"
            record = row(rid, f.STUDENT, repeat, True, family=family, student=True)
            record.update(
                ordinal=145, case_pattern=1, variant="base", repeat=repeat,
                native_decoding={"reasoning_effort": "low"},
            )
            checksum = f.digest(record)
            write_new(path / "nodes" / (checksum + ".json"), record)
            records["sha256:" + checksum] = dict(
                producer_run_id=rid, scenario_id=record["scenario_id"], student_model=f.STUDENT,
                model_revision=f.STUDENT_REV, repeat=repeat, source_sha256=None,
            )
        body = dict(schema=nodes.NODES, producer="trainer", rights="owned_synthetic_training_and_review",
                    registry_sha256="sha256:" + f.digest(programs.sandbox(family)), records=records)
        signature = b64encode(key.sign(_json(body).encode())).decode()
        write_new(path / "nodes.json", dict(body, signature=signature))
        return path

    # Only the native tool replay needs a real checkout. Keep index authentication,
    # dossier hashes, builder matching and repetition checks on the production path.
    monkeypatch.setattr(nodes, "node_trajectory", lambda original, **kwargs: original)
    return key.public_key(), bundle


def test_grouped_replay_rejects_replaced_signed_index(signed_draws):
    from contextlib import contextmanager
    from types import SimpleNamespace

    key, bundle = signed_draws
    path = bundle("first", "P9", [0])
    replacement = bundle("other", "P9", [1])

    @contextmanager
    def sources(builder):
        path.rename(path.with_name("previous"))
        replacement.rename(path)
        yield None, SimpleNamespace(source_revision=builder)

    with pytest.raises(ValueError, match="signed node index changed"):
        list(f.signed_students([path], None, None, key, sources_for_builder=sources))


def test_grouped_replay_preserves_order_and_checks_repeats_across_bundles(signed_draws, monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from lab_arena.collection_programs import sandbox

    key, bundle = signed_draws
    first = bundle("first", "P9", [0, 1])
    middle = bundle("middle", "P7", [0])
    last = bundle("last", "P9", [2])
    opened = []
    active = []

    @contextmanager
    def sources(builder):
        assert not active
        opened.append(builder)
        active.append(builder)
        try:
            yield None, SimpleNamespace(source_revision=builder)
        finally:
            active.pop()

    # Exercise the disk-backed path even with tiny synthetic records.
    monkeypatch.setattr(f.tempfile, "SpooledTemporaryFile", lambda **kw: f.tempfile.TemporaryFile())
    bundles = [first, middle, last]
    expected = []
    for folder, family in zip(bundles, ("P9", "P7", "P9"), strict=True):
        producer = SimpleNamespace(source_revision=sandbox(family)["builder"])
        expected.extend(f.signed_students([folder], None, producer, key))
    actual = list(f.signed_students(bundles, None, None, key, sources_for_builder=sources))
    assert f.encoded(actual) == f.encoded(expected)
    assert opened == [sandbox("P9")["builder"], sandbox("P7")["builder"]]
    assert not active

    duplicate = bundle("duplicate", "P9", [0])
    with pytest.raises(ValueError, match="duplicate node repetition"):
        list(f.signed_students([first, middle, duplicate], None, None, key, sources_for_builder=sources))
    assert not active


def test_grouped_replay_rejects_buffer_corruption(signed_draws, monkeypatch):
    from contextlib import nullcontext
    from io import BytesIO
    from types import SimpleNamespace

    class CorruptBuffer(BytesIO):
        def read(self, n):
            data = super().read(n)
            return data.replace(b"trainer", b"changed")

    key, bundle = signed_draws
    path = bundle("first", "P9", [0])
    spool = CorruptBuffer()
    monkeypatch.setattr(f.tempfile, "SpooledTemporaryFile", lambda **kw: spool)

    def sources(revision):
        return nullcontext((None, SimpleNamespace(source_revision=revision)))

    with pytest.raises(ValueError, match="verified node row changed"):
        next(f.signed_students([path], None, None, key, sources_for_builder=sources))
    assert spool.closed
