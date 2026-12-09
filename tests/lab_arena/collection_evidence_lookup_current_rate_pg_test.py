"""Evidence lookups on the current schema: the 1.30x cutover (859/860), rate-free grants (882) and 903."""

from contextlib import closing

import pytest

from lab_arena.collection_pool import research_terms_by_rate
from tests.lab_arena.collection_evidence_lookup_payer_pg_test import (
    PDL_FOUND,
    SCRIPTS,
    digest,
    enroll,
    finish,
    full_plan,
    install_903,
    lease,
    payees,
)
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_rate_independent_pg_test import production_shape
from tests.lab_arena.collection_rate_migration_pg_test import stack
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    current, db, pool, ranked_pool,
)

EPOCH = 205


def test_current_rate_evidence_job_pays_deepline_payer_and_other_research_stays_refused(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    for version in (880, 882, 885, 890):
        install(p, version)
    with closing(p.driver.connect(**p.dsn)) as connection, connection.cursor() as cursor:
        connection.autocommit = True
        cursor.execute("SET ROLE rate_test_migrator")
        cursor.execute(next(SCRIPTS.glob("896-*.sql")).read_text())
    install_903(p)
    one_provider = research_terms_by_rate("openrouter")[13000][1]
    assert research_terms_by_rate("deepline")[13000][1] == one_provider
    model_payer = enroll(p, 5, "openrouter", terms=one_provider)
    tool_payer = enroll(p, 6, "deepline", terms=one_provider)
    joint = research_terms_by_rate()[13000][1]
    token = "sha256:" + digest("current-evidence")
    evidence = lease(p, token, "current-evidence", ["research-evidence-" + "1" * 16], budget=300_000,
                     epoch=EPOCH, terms=joint)
    assert evidence is not None and evidence["reward_rate_bps"] == 13000
    assert evidence["registration_id"] == model_payer["rid"]
    settled = full_plan(p, evidence, token, tool_payer, PDL_FOUND, "cur")
    assert finish(p, evidence, token, epoch=EPOCH)["status"] == "accepted"
    target = -(-settled * 13000 // 10000)
    assert target == 348_400
    assert p.sql("select price_microusd from collection_jobs where job_id=%s", (evidence["job_id"],), owner=True) == target
    assert payees(p, evidence) == {tool_payer["hotkey"]: target}

    other = lease(p, token, "current-other", ["research-acme"], budget=300_000, epoch=EPOCH, terms=joint)
    assert other is not None
    full_plan(p, other, token, tool_payer, PDL_FOUND, "other")
    with pytest.raises(p.driver.Error, match="missing verified collection funding"):
        finish(p, other, token, epoch=EPOCH)
