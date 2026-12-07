-- Owner approval of two exact frontier backfill windows for the reviewed
-- queue-priority operator (844). Only digests, counts, purposes and combined
-- original caps are public. The private receipts stay in the collection
-- gateway's research-receipts directory. Applying a receipt still rechecks
-- every draw under the claim lock, and the native claim, signed caps, epoch
-- governor, leases, grading and rewards are unchanged.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

DO $frontier_scope_preflight$
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regprocedure('arena_ops.prioritize_registered_draws(text,boolean)') IS NULL THEN
    RAISE EXCEPTION 'queue priority operator is missing';
  END IF;
END
$frontier_scope_preflight$;

INSERT INTO arena_ops.approved_scopes
  (scope_sha256,purpose,slot_count,max_spend_microusd)
VALUES
  ('3c73e710938cdb14a44f43fee28aa0cff113797bd567d7d4771a2b8aa7de04d2',
   'Frontier backfill Dec 7: unissued train P7-P10 C1/C2 Kimi K3.1 Pro and Qwen 3.8 draws, cells with at least 90% acceptance',
   3388,596880000),
  ('b4af2214e638268f9a8053a1d5eab6e475952cfe52b114a6457684649582f020',
   'Frontier backfill Dec 7: unissued train P7-P10 C1/C2 DeepSeek V4 Pro and Mistral Large 4 draws, cells with at least 90% acceptance',
   3555,301320000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $frontier_scope_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
         ('3c73e710938cdb14a44f43fee28aa0cff113797bd567d7d4771a2b8aa7de04d2',3388,596880000::bigint),
         ('b4af2214e638268f9a8053a1d5eab6e475952cfe52b114a6457684649582f020',3555,301320000::bigint)))
     <> 2 THEN
    RAISE EXCEPTION 'approved frontier backfill scopes differ';
  END IF;
END
$frontier_scope_check$;
COMMIT;
