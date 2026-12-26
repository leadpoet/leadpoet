-- Poet sales-fresh-2026-12-25. Open the rest of wave 1 after both replies of every opening pair are accepted and billed.
-- templates 9e322ba8b89937e91b113e95298f2de0ef8ebf7de44e0e2a6afeb50ee1596a46
-- design    6d7372283f096910939ece870810474ea6acd52c8d9db4f0ea781c09d3d1a93f
-- Opens 10 windows, 196 slots, at most $1.477154 of SN71 provider charges.
-- Written by scripts/prepare_sales_study.py from 1182 to 1184. It selects, claims and dispatches nothing.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  arm constant text := 'Fresh writing 832 (sales-fresh-2026-12-25) wave ';
  wave_one constant text[] := ARRAY[
    'pool-42b30e5c27a51d556c0baf4f9054c3b3882f76ee2a1a78e28aecfcc01d9aff5a',
    'pool-75197f05d0aca2323758512c20417e7e59b647d53222880eb44870aa93a549e3'];
  targets text[]; pinned text; changed integer;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,arm) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         encode(sha256(convert_to(string_agg(scope_sha256||':'||slot_count||':'||max_spend_microusd||';',
            '' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
    INTO targets,pinned FROM arena_ops.approved_scopes
   WHERE starts_with(purpose,arm) AND purpose LIKE '%) wave 1 depth %' AND purpose NOT LIKE '% part 1';
  IF pinned IS DISTINCT FROM 'be92590f2ce23819eb1ddf043acdb1ad44bd9a7dbfc79609404655d83a233e28'
  THEN RAISE EXCEPTION 'Fresh writing 832 wave 1 windows differ'; END IF;
  -- Rerunning after these windows open changes nothing.
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND NOT enabled)
  THEN RETURN; END IF;
  -- Windows that must already be open, and no others.
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets))<>2
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
       WHERE starts_with(purpose,arm) AND enabled AND NOT scope_sha256=ANY(targets) AND NOT (purpose LIKE '%) wave 1 depth % part 1'))
  THEN RAISE EXCEPTION 'Fresh writing 832 wave 1 open windows differ'; END IF;
  IF EXISTS (SELECT FROM unnest(wave_one) AS t(bid)
              WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'Fresh writing 832 wave 1 needs every opening pair accepted and billed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed<>10 THEN RAISE EXCEPTION 'Fresh writing 832 wave 1 partial release'; END IF;
END $release$;
COMMIT;
