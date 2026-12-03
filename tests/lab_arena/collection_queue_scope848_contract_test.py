"""Owner-only receipt enrollment never widens the capture reader surface."""

from pathlib import Path


SQL = (Path(__file__).resolve().parents[2] / "scripts/848-register-queue-scopes.sql").read_text(
    encoding="utf-8"
)


def test_registration_is_bounded_to_an_approved_registered_draw_set():
    assert "arena_ops.register_collection_queue_scope_v1(p_receipt text)" in SQL
    assert "scope_hash := encode(sha256(convert_to(p_receipt,'UTF8')),'hex')" in SQL
    assert "FROM arena_ops.approved_scopes" in SQL
    assert "arena_ops.classify_registered_draws(receipt_doc)" in SQL
    assert "jsonb_array_length(receipt_doc->'slots') IS DISTINCT FROM expected_slots" in SQL
    assert "slot_fields" in SQL
    assert "malformed_slots" in SQL
    assert "queue scope receipt contains malformed slot tuple" in SQL
    assert "CREATE TABLE IF NOT EXISTS arena_ops.collection_queue_scope_registry" in SQL
    assert "(scope_sha256,queue_scope_receipt,scope_members)" in SQL
    assert "scope_members jsonb NOT NULL" in SQL
    assert "jsonb_agg(jsonb_build_array(batch_id,slot)" in SQL
    assert "queue_scope_receipt=EXCLUDED.queue_scope_receipt" in SQL
    assert "queue_scope_doc" not in SQL
    assert "queue scope receipt does not match its approved registered draw set" in SQL


def test_registration_grants_no_site_or_public_access():
    assert "REVOKE ALL ON FUNCTION arena_ops.register_collection_queue_scope_v1(text)" in SQL
    assert "FROM PUBLIC,anon,authenticated,service_role,lab_arena_service" in SQL
    assert "FROM arena_queue_priority" in SQL
    assert "REVOKE ALL ON arena_ops.collection_queue_scope_registry" in SQL
    assert "queue_scope_receipt" in SQL
