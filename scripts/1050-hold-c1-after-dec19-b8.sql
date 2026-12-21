-- Owner review after Dec 19 B8. B7 and B8 share one eight-draw case.
-- Hold only the unused tail of 1029, 1037 and 1038. No withdrawal of selected
-- jobs, receipt changes or new authority. Resumption needs a reviewed release.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

-- Same lock order as automatic refill. Manual apply takes FOR SHARE on its
-- approval. Check priority history in a fresh snapshot after taking row locks.
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
DO $hold$
DECLARE
  hashes text[];
BEGIN
  IF current_setting('transaction_isolation') <> 'read committed' THEN
    RAISE EXCEPTION 'review requires READ COMMITTED';
  END IF;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C")
    INTO hashes FROM (
      SELECT scope_sha256 FROM arena_ops.approved_scopes
       WHERE purpose ~ '^auto-refill: C1 base Dec (19 window B, reasoning-off lane, Qwen3[.]8-27B (9|1[0-6])|20 window [AB], reasoning-off lane, Qwen3[.]8-27B ([1-9]|1[0-6]))/16, 2,500 draws, fresh cells, 8 per cell [(]Qwen P9[)]$'
         AND slot_count=2500 AND max_spend_microusd=112500000
       ORDER BY scope_sha256 FOR UPDATE
    ) target;
  -- SHA-256 of the sorted concatenation of the 40 original receipt digests.
  IF cardinality(hashes) IS DISTINCT FROM 40 OR
     encode(sha256(convert_to(array_to_string(hashes,''),'UTF8')),'hex')
       IS DISTINCT FROM 'c8691c305865479eafaa8d425e1364ad63d3f169198aa9a853961af6fa40ef4d' THEN
    RAISE EXCEPTION 'unexpected C1 receipt set';
  END IF;
  IF EXISTS (SELECT FROM arena_ops.priority_audit WHERE applied AND scope_sha256=ANY(hashes)) THEN
    RAISE EXCEPTION 'C1 tail already selected, recheck the boundary';
  END IF;
  UPDATE arena_ops.approved_scopes SET enabled=false
   WHERE enabled AND scope_sha256=ANY(hashes);
END
$hold$;
COMMIT;
