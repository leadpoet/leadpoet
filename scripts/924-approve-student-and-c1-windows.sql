-- Inkling Mini student draws and the remaining C1 base windows after 919 and 921.
--
-- Approve 3 owner opt-in auto-refill windows with 1,598 untouched, registered draws
-- (39.19 USD of original caps). A read-only arena_ops.classify_registered_draws
-- dry run at about 00:18Z Dec 11 classified every draw 'add'.
-- 1. 612 unissued Inkling Mini (reasoning-off) student draws on P8 base, brief and review
--    cases (9.18 USD). Mini fails these case families 12-24% of the time, about 100 expected
--    mistakes, which the gateway turns into C4 correction packs. P9 base (3% failure) is left out.
-- 2. 842 C1 base draws (26.41 USD) under 919's rules: repeats 5-8 of teacher cells
--    with both passes and failures in at least four graded draws, then two draws per
--    never-attempted cell, counting a job in any pack as an attempt. No cell exceeds eight.
-- 3. 144 DeepSeek Flash draws in their own window (3.60 USD), for the same reason as 919.
-- Every pack is on the current P7-P10 sandbox registry revision (checked against the
-- gateway offer files); older retired revisions are left out. Kimi is left out on cost.
-- The 878 rule runs non-correction windows oldest first, so these follow the two unused 919
-- C1 windows and the student window runs before the new C1 windows.
-- The private receipts stay with the operator; the owner registers each exact receipt with
-- arena_ops.register_auto_refill_reserve_v1 (875).
-- Signed caps, the epoch governor, 1.30x rewards, grading and payment are unchanged.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30s';

DO $preflight$
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regprocedure('public.collection_auto_refill_v1()') IS NULL
     OR to_regprocedure('arena_ops.register_auto_refill_reserve_v1(text)') IS NULL THEN
    RAISE EXCEPTION 'auto-refill prerequisites are missing';
  END IF;
END
$preflight$;

-- Rows are listed in run order; created_at follows it.
INSERT INTO arena_ops.approved_scopes
  (scope_sha256,purpose,slot_count,max_spend_microusd)
VALUES
  ('15be633d8720eeac05d70600bfc494a4310af1f264310ac591116ab1bca1fb87',
   'auto-refill: Inkling Mini student window, 612 unissued reasoning-off student draws on P8 base, brief and review cases (12-24% family failure), to restart correction supply',
   612,9180000),
  ('0c2e89c56eb7366b602d901ad8dd421a3875e09023ebd06ac1697fec66628432',
   'auto-refill: C1 base window, 842 draws: repeats 5-8 of mixed-outcome teacher cells, then two per never-attempted Mistral, Pro, Qwen or Nemotron cell (P7-P10, current revisions)',
   842,26410000),
  ('f6a53bf7fddf95c62cd2f66e7ada7e9a1b02d750c2adae84fecdac4b84290966',
   'auto-refill: C1 base window, 144 draws, two per never-attempted DeepSeek Flash cell (P7-P10, current revisions), skipped while Flash is on provider hold',
   144,3600000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill:%'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('15be633d8720eeac05d70600bfc494a4310af1f264310ac591116ab1bca1fb87',612,9180000::bigint),
         ('0c2e89c56eb7366b602d901ad8dd421a3875e09023ebd06ac1697fec66628432',842,26410000::bigint),
         ('f6a53bf7fddf95c62cd2f66e7ada7e9a1b02d750c2adae84fecdac4b84290966',144,3600000::bigint)))
     <> 3 THEN
    RAISE EXCEPTION 'approved 924 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
