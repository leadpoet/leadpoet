"""The private queue reader stays aggregate-only and fails closed by scope."""

from pathlib import Path


SQL = (Path(__file__).resolve().parents[2] / "scripts/847-collection-queue-status-reader.sql").read_text(
    encoding="utf-8"
)


def test_queue_readers_are_security_definer_and_capture_role_only():
    assert "CREATE OR REPLACE FUNCTION public.collection_queue_status_v1()" in SQL
    assert "CREATE OR REPLACE FUNCTION public.collection_queue_scope_status_v1(p_receipt text)" in SQL
    assert SQL.count("SECURITY DEFINER") >= 2
    assert "GRANT EXECUTE ON FUNCTION public.collection_queue_status_v1()" in SQL
    assert "FROM PUBLIC,anon,authenticated,service_role,leadpoet_capture_reader" in SQL
    assert "FROM PUBLIC,anon,authenticated,service_role" in SQL
    assert "TO leadpoet_capture_reader" in SQL


def test_queue_contract_keeps_unrestricted_and_expired_states_distinct():
    assert "'selection_mode',CASE WHEN finite_selection THEN 'finite_selection'" in SQL
    assert "ELSE 'fallback_pool' END" in SQL
    assert "'expired_running'" in SQL
    assert "lease_expires_at<v_observed_at" in SQL
    assert "'health','configuration_only'" in SQL
    assert "'queued_slots',CASE WHEN finite_selection THEN unissued_slots END" in SQL
    assert "'eligible_slots',NULL" in SQL
    assert "'workflows',workflow_rows" in SQL
    assert "model+route" in SQL
    assert "rb.model IS NOT NULL" not in SQL


def test_scope_reader_hashes_approved_receipts_and_returns_no_raw_identity():
    assert "scope_hash := encode(sha256(convert_to(p_receipt,'UTF8')),'hex')" in SQL
    assert "FROM arena_ops.approved_scopes" in SQL
    assert "arena_ops.classify_registered_draws(receipt_doc)" in SQL
    assert "queue scope receipt is not approved" in SQL
    assert "queue scope receipt does not match its approved registered draw set" in SQL
    assert "jsonb_array_length(receipt_doc->'slots') IS DISTINCT FROM expected_slots" in SQL
    assert "slot_fields" in SQL
    assert "malformed_slots" in SQL
    assert "queue scope receipt contains malformed slot tuple" in SQL
