"""The real governed PostgreSQL allocator consults the owner-controlled sandbox admission."""

from pathlib import Path
from psycopg2.extras import Json
import pytest
from lab_arena.collection_programs import _hash, sandbox
from tests.lab_arena.collection_pool_reward_rate_pg_test import migrate
from tests.lab_arena.collection_standing_pool_pg_test import db, pool


def test_774_catalog_fails_closed_and_preserves_allocator_permissions(pool):
    migrate(pool)
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    with pool.driver.connect(**pool.dsn) as conn, conn.cursor() as c:
        c.execute("SET ROLE rate_test_migrator")
        c.execute((scripts / "773-governed-standing-workers.sql").read_text())
        c.execute((scripts / "774-registered-sales-sandboxes.sql").read_text())
        first = {"P9": "sha256:dbd16488760b192b79e2762b9fa1f967c8b37a8a6d58d5928e0d40fb425a53d0",
                 "P10": "sha256:9d68e74d091899fc613453b7a941050421cc7994f34979e55442c8662c338936"}
        for f in ("P7", "P8", "P9", "P10"):
            c.execute("SELECT public.collection_registered_sandbox_v1(%s)", (f,))
            assert c.fetchone()[0] == {
                "kind": "train",
                "registry_sha256": _hash(sandbox(f, first.get(f))),
            }
        for sid, allowed in [
            ("P7-s10000000", True),
            ("P8-s20000002", True),
            ("P9-s30000004", True),
            ("P9-s81000", True),
            ("P10-s40000007", False),
            ("P7-s199", False),
            ("P77-s10000000", False),
            ("C06-s3001", False),
        ]:
            c.execute("SELECT public.collection_trainable_scenario_v1(%s)", (sid,))
            assert c.fetchone()[0] is allowed
        c.execute(
            "INSERT INTO public.collection_registered_sandboxes VALUES ('P77','evaluation',%s),('P88','train',%s)",
            ("sha256:" + "b" * 64, "sha256:" + "a" * 64),
        )
        c.execute(
            "SELECT public.collection_trainable_scenario_v1('P77-s10000000'), public.collection_trainable_scenario_v1('P88-s10000000')"
        )
        assert c.fetchone() == (False, True)
        c.execute(
            "SELECT pg_get_functiondef('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure)"
        )
        assert c.fetchone()[0].count("collection_trainable_scenario_v1(s.id)") == 2
        c.execute(
            "SELECT has_table_privilege('lab_arena_service','public.collection_registered_sandboxes','INSERT'),has_function_privilege('lab_arena_service','public.collection_registered_sandbox_v1(text)','EXECUTE')"
        )
        assert c.fetchone() == (False, True)


def test_revised_registered_worlds_admit_only_new_hashes_and_keep_issued_jobs(pool):
    from uuid import uuid4
    from lab_arena import collection_programs as programs
    from lab_arena.collection_experiment import load_experiment
    from lab_arena.collection_governor import GovernedIntake
    from lab_arena.collection_pool import POOL_TERMS_HASH
    from lab_arena.store import FUNCTION_SIGNATURES
    from scripts.collection_program_schedule import _pack
    from tests.lab_arena.collection_judge_test import PROMPT
    from tests.lab_arena.collection_pool_reward_rate_pg_test import NEW_TERMS
    from tests.lab_arena.collection_v3_governor_pg_test import capacity, install_governor

    p = pool
    migrate(p)
    install_governor(p)
    scripts = Path(__file__).resolve().parents[2] / "scripts"

    def migration(name):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
            c.execute("SET ROLE rate_test_migrator")
            c.execute((scripts / name).read_text())

    migration("774-registered-sales-sandboxes.sql")
    p.activate()
    p.register(0, 0, 1_000_000, alter={"terms_sha256": NEW_TERMS})
    capacity(p)
    token = "sha256:" + "c" * 64

    def pack(family, historical=False, digest=None):
        entry = programs.initial_sandbox(family) if historical else sandbox(family, digest)
        doc = programs.program("C2", family, "brief", registry_sha256=_hash(entry))
        models = (programs.CLOSE, programs.FAR)
        raw = _pack(doc, [{"scenario_id": family + "-s20000000"}], models, dict.fromkeys(models, 100_000))
        return load_experiment(raw, PROMPT)

    def request(spec, *, expect=None, job=None, settings=None, cases=None, governed=True):
        models = [arm["model"] for _, arm, _ in spec.slots]
        routes = {model: spec.raw["routes"][model] for model in models}
        if settings:
            routes["_registry_settings_sha256"] = settings
        args = [job or str(uuid4()), token, spec.batch_id, "live", p.harness,
                Json(cases or [case["scenario_id"] for case, _, _ in spec.slots]),
                Json(models), Json(dict.fromkeys(models, 0)), Json(dict.fromkeys(models, 100_000)),
                POOL_TERMS_HASH, expect]
        if governed:
            return p.rpc("governed_claim", *args, 201, Json(routes))
        return p.rpc("priced_claim", *args)

    old = pack("P9", historical=True)
    before = request(old, expect="*")
    assert before["slot"] == 0
    migration("775-revise-sales-sandbox-registrations.sql")

    second_hashes = {
        "P9": "sha256:bc01e547f16ce7869fda052cebcd44757f21179dd401a5ee28580c16921c0aa2",
        "P10": "sha256:fa96858329a26c2cddd8d9c0371180651132b8953091a77b0a9091e6357a01c7",
    }
    predecessors = {family: pack(family, digest=digest) for family, digest in second_hashes.items()}
    for family, spec in predecessors.items():
        assert p.rpc("registered_sandbox", family)["registry_sha256"] == second_hashes[family]
        assert request(spec, settings=spec.settings_hash)["model"] in (programs.CLOSE, programs.FAR)
    predecessor = predecessors["P9"]
    issued = request(predecessor, settings=predecessor.settings_hash, expect="*")
    assert issued["batch_id"] == predecessor.batch_id
    migration("781-sales-contact-citation-registrations.sql")
    migration("781-sales-contact-citation-registrations.sql")
    assert request(predecessor, job=issued["job_id"], expect="*", settings=predecessor.settings_hash) == issued

    class Native:
        def rpc(self, name, args):
            fields = FUNCTION_SIGNATURES[name]
            assert {field for field, _ in fields} == args.keys()
            return p.rpc(name[len("collection_"):-3],
                         *[Json(args[k]) if t == "jsonb" else args[k] for k, t in fields])

    for family in ("P7", "P8"):
        assert pack(family).batch_id == pack(family, historical=True).batch_id
        assert request(pack(family))["model"] in (programs.CLOSE, programs.FAR)

    denied = {"error": "current_sandbox_registration_required"}
    for family in ("P9", "P10"):
        original, revised = pack(family, historical=True), pack(family)
        assert original.batch_id == "pool-" + original.settings_hash[7:]
        assert revised.batch_id != "pool-" + revised.settings_hash[7:]
        assert original.batch_id != revised.batch_id
        assert p.rpc("registered_sandbox", family) == {"kind": "train", "registry_sha256": _hash(sandbox(family))}
        assert request(original) == denied and request(original, expect="*") == denied
        previous = predecessors[family]
        assert previous.batch_id != revised.batch_id
        assert request(previous, settings=previous.settings_hash) == denied
        assert request(original, settings=revised.settings_hash) == denied
        assert request(original, governed=False) == denied
        assert request(revised) == denied
        assert request(revised, settings=original.settings_hash) == denied
        assert request(revised, settings=revised.settings_hash,
                       cases=[family + "-s20000000"] * 7 + ["P8-s20000000"]) == denied
        assert request(revised, settings=revised.settings_hash,
                       cases=[family + "-s20000000"] * 7 + [family + "-s1000"]) == denied
        intake = GovernedIntake(Native(), None, 201, revised.routes, lambda: 201)
        model = intake.claim_pool(revised, p.harness, expected_model=None)["model"]
        corrected = intake.claim_pool(revised, p.harness, expected_model=model)
        assert corrected["batch_id"] == revised.batch_id
        assert corrected["reward_rate_bps"] == 15000 and corrected["slot"] == 0

    assert request(old, job=before["job_id"], expect="*") == before
    assert p.rpc("batch_jobs", old.batch_id)[0]["job_id"] == before["job_id"]
    assert p.sql("select count(*) from public.collection_registered_sandboxes",owner=True) == 8
    with pytest.raises(p.driver.Error):
        p.sql("UPDATE public.collection_registered_sandboxes SET kind='evaluation' WHERE family='P9' AND revision=1", owner=True)
    with pytest.raises(p.driver.Error):
        p.sql("INSERT INTO public.collection_registered_sandboxes(family,kind,registry_sha256) "
              "VALUES ('P88','train',%s)", ('sha256:' + 'b'*64,))
