-- Correction windows ahead of repeated C1 base draws.
--
-- 1. Approve 10 correction windows as owner opt-in auto-refill reserves: 25,556
--    exact-state teacher continuations (1,354.55 USD of original caps) for 12,778
--    staged C4 decisions that were never attempted. Each decision is a verified
--    funded-failure or student mistake on a current-revision P7-P10 case whose source
--    matches its content hash. A window takes only the first draw of each of the
--    decision's two frozen teacher arms; second draws stay unselected. The private
--    receipts stay in the collection gateway's research-receipts directory; the owner
--    registers each exact receipt with arena_ops.register_auto_refill_reserve_v1 (875).
--    The 878 rule runs 'auto-refill: correction' windows first.
-- 2. Withdraw the unissued first-priority draws of the 48 C1 base frontier windows
--    approved in 876. They repeat the same case and model up to eight times, and 45%
--    of those cells pass all eight. While they stay first, first-priority supply sits
--    above the refill target for about a day and no correction window can start.
--    Issued, running and settled draws, evaluation holds, other ranks and every
--    non-C1 draw are unchanged. A later migration re-approves at most four draws per
--    case and model behind the corrections.
-- Signed caps, the epoch governor, 1.30x rewards, grading and payment are unchanged.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '120s';

DO $preflight$
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('arena_ops.collection_auto_refill_reserves') IS NULL
     OR to_regclass('arena_ops.collection_queue_scope_registry') IS NULL
     OR to_regclass('public.collection_selected_slots') IS NULL
     OR to_regclass('public.collection_jobs') IS NULL
     OR to_regprocedure('public.collection_auto_refill_v1()') IS NULL
     OR to_regprocedure('public.collection_held_evaluation_draws_v1()') IS NULL
     OR to_regprocedure('arena_ops.register_auto_refill_reserve_v1(text)') IS NULL THEN
    RAISE EXCEPTION 'auto-refill prerequisites are missing';
  END IF;
END
$preflight$;

-- The queue operator's apply lock.
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $withdraw_c1_base$
DECLARE
  removed integer;
  left_ready integer;
BEGIN
  WITH c1 AS (
    SELECT DISTINCT x->>0 AS batch_id,(x->>1)::integer AS slot
      FROM arena_ops.approved_scopes s
      JOIN (SELECT q.scope_sha256,q.queue_scope_receipt AS receipt
              FROM arena_ops.collection_queue_scope_registry q
            UNION
            SELECT a.scope_sha256,a.receipt FROM arena_ops.collection_auto_refill_reserves a) r
        ON r.scope_sha256=s.scope_sha256
     CROSS JOIN LATERAL jsonb_array_elements(r.receipt::jsonb->'slots') x
     WHERE s.purpose LIKE 'auto-refill: fresh C1 base window%'
  ), held AS MATERIALIZED (
    SELECT public.collection_held_evaluation_draws_v1() AS draws
  ), gone AS (
    DELETE FROM public.collection_selected_slots t
     USING c1 CROSS JOIN held
     WHERE t.batch_id=c1.batch_id AND t.slot=c1.slot AND t.work_rank=0
       AND NOT coalesce((held.draws->t.batch_id) ? t.slot::text,false)
       AND NOT EXISTS (SELECT FROM public.collection_jobs j
                        WHERE j.batch_id=t.batch_id AND j.slot=t.slot)
    RETURNING 1)
  SELECT count(*) INTO removed FROM gone;

  WITH c1 AS (
    SELECT DISTINCT x->>0 AS batch_id,(x->>1)::integer AS slot
      FROM arena_ops.approved_scopes s
      JOIN (SELECT q.scope_sha256,q.queue_scope_receipt AS receipt
              FROM arena_ops.collection_queue_scope_registry q
            UNION
            SELECT a.scope_sha256,a.receipt FROM arena_ops.collection_auto_refill_reserves a) r
        ON r.scope_sha256=s.scope_sha256
     CROSS JOIN LATERAL jsonb_array_elements(r.receipt::jsonb->'slots') x
     WHERE s.purpose LIKE 'auto-refill: fresh C1 base window%')
  SELECT count(*) INTO left_ready
    FROM public.collection_selected_slots t JOIN c1 USING (batch_id,slot)
   WHERE t.work_rank=0
     AND NOT coalesce(((SELECT public.collection_held_evaluation_draws_v1())->t.batch_id) ? t.slot::text,false)
     AND NOT EXISTS (SELECT FROM public.collection_jobs j
                      WHERE j.batch_id=t.batch_id AND j.slot=t.slot);
  -- A second apply removes nothing and still finds none left.
  IF left_ready<>0 THEN
    RAISE EXCEPTION 'C1 base withdrawal differs: removed %, left %',removed,left_ready;
  END IF;
  RAISE NOTICE 'withdrew % unissued C1 base draws',removed;
END
$withdraw_c1_base$;

INSERT INTO arena_ops.approved_scopes
  (scope_sha256,purpose,slot_count,max_spend_microusd)
VALUES
  ('5f3fc67fd2aceab9160ace47b10d925022c68abfc7aa218d0c11dfe550ae6abc',
   'auto-refill: correction window 1/10, one draw per frozen teacher arm for 1,278 never-attempted C4 teacher and student mistakes on current-revision P7-P10',
   2556,132080000),
  ('bf3ae0f841a79c7a1fc59222d8bff067359a5553f5c2538b2dbe7a64d6ba1998',
   'auto-refill: correction window 2/10, one draw per frozen teacher arm for 1,278 never-attempted C4 teacher and student mistakes on current-revision P7-P10',
   2556,134420000),
  ('7c2add9eb502b4d3101cfe27c730b12cc344c54b806a5b522bf705477e78ed87',
   'auto-refill: correction window 3/10, one draw per frozen teacher arm for 1,278 never-attempted C4 teacher and student mistakes on current-revision P7-P10',
   2556,135620000),
  ('25a3ccf5b763fe50bb899af2d48b77ae4576032cc1ce11f26493d46fbdb0ce80',
   'auto-refill: correction window 4/10, one draw per frozen teacher arm for 1,278 never-attempted C4 teacher and student mistakes on current-revision P7-P10',
   2556,134695000),
  ('33c2032355ca4db4e2ea33e2da76aa107a417ed0e3944748708142792b07d203',
   'auto-refill: correction window 5/10, one draw per frozen teacher arm for 1,278 never-attempted C4 teacher and student mistakes on current-revision P7-P10',
   2556,137075000),
  ('f9b0297b110461d199cb71ce6c20bcdfd4ead9669412d3aead1035c629fa93ba',
   'auto-refill: correction window 6/10, one draw per frozen teacher arm for 1,278 never-attempted C4 teacher and student mistakes on current-revision P7-P10',
   2556,137145000),
  ('463b56300db7a7f0e0f305716f2c659855cc48a9b0d49813e4459ead26ff1d10',
   'auto-refill: correction window 7/10, one draw per frozen teacher arm for 1,278 never-attempted C4 teacher and student mistakes on current-revision P7-P10',
   2556,136030000),
  ('fd33098501f642314d55ef949349ceef7cf6a4b2415c3d85ebe20c637807feae',
   'auto-refill: correction window 8/10, one draw per frozen teacher arm for 1,278 never-attempted C4 teacher and student mistakes on current-revision P7-P10',
   2556,135555000),
  ('853b2843a3de2dcdc107e5479bbf07baf54795678ff796987098bb052c04ef5c',
   'auto-refill: correction window 9/10, one draw per frozen teacher arm for 1,278 never-attempted C4 teacher and student mistakes on current-revision P7-P10',
   2556,137650000),
  ('4c1e590d2c7c561d4ed5ce73fce3840b56b2b54d0b9a598ab4caf75f8602429d',
   'auto-refill: correction window 10/10, one draw per frozen teacher arm for 1,276 never-attempted C4 teacher and student mistakes on current-revision P7-P10',
   2552,134280000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: correction%'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('5f3fc67fd2aceab9160ace47b10d925022c68abfc7aa218d0c11dfe550ae6abc',2556,132080000::bigint),
         ('bf3ae0f841a79c7a1fc59222d8bff067359a5553f5c2538b2dbe7a64d6ba1998',2556,134420000::bigint),
         ('7c2add9eb502b4d3101cfe27c730b12cc344c54b806a5b522bf705477e78ed87',2556,135620000::bigint),
         ('25a3ccf5b763fe50bb899af2d48b77ae4576032cc1ce11f26493d46fbdb0ce80',2556,134695000::bigint),
         ('33c2032355ca4db4e2ea33e2da76aa107a417ed0e3944748708142792b07d203',2556,137075000::bigint),
         ('f9b0297b110461d199cb71ce6c20bcdfd4ead9669412d3aead1035c629fa93ba',2556,137145000::bigint),
         ('463b56300db7a7f0e0f305716f2c659855cc48a9b0d49813e4459ead26ff1d10',2556,136030000::bigint),
         ('fd33098501f642314d55ef949349ceef7cf6a4b2415c3d85ebe20c637807feae',2556,135555000::bigint),
         ('853b2843a3de2dcdc107e5479bbf07baf54795678ff796987098bb052c04ef5c',2556,137650000::bigint),
         ('4c1e590d2c7c561d4ed5ce73fce3840b56b2b54d0b9a598ab4caf75f8602429d',2552,134280000::bigint)))
     <> 10 THEN
    RAISE EXCEPTION 'approved correction windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
