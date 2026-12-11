-- Inkling Mini student windows on fresh C3 base packs, approved by Gavin on Dec 11 UTC.
--
-- Approve 7 owner opt-in auto-refill windows with 16,880 draws (253.20 USD of original
-- caps; about 0.0037 USD per job at recent prices, so about 62 USD expected).
-- The operator staged 88 hosted C3 packs with `prepare-v3 C3 --student-model
-- thinkingmachines/inkling-2-mini --recommended-caps --followups`: P10 base ordinals 1200-2399
-- (1,200 cases) and P8 base ordinals 1390-1399 and 1500-2399 (910 cases), eight draws each.
-- None of these cases had a Mini slot; the staging tool refuses an equivalent funded slot.
-- Mini fails these case families about 11-12% of the time, so about 1,900 expected
-- mistakes, which the --followups watcher turns into C4 correction packs.
-- A read-only arena_ops.classify_registered_draws dry run at about 01:35Z Dec 11 reported
-- every draw 'awaiting_native_registration': the packs register natively on their first
-- claim, which register_auto_refill_reserve_v1 (875) accepts.
-- The 878 rule runs non-correction windows oldest first, so these follow 924.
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
  ('08fed4ecfe412929d79d939469f6f846f218f0badccb46418de109ea85473988',
   'auto-refill: Inkling Mini student window 1/7, 2,416 draws, eight per never Mini-run P10 base case on fresh C3 packs, to supply Mini mistakes for correction',
   2416,36240000),
  ('72f0a5e9f6cad9e3bdc1ba6cc0af10f9afab3016047df5f1d7501f3b0049a2d0',
   'auto-refill: Inkling Mini student window 2/7, 2,416 draws, eight per never Mini-run P10 base case on fresh C3 packs, to supply Mini mistakes for correction',
   2416,36240000),
  ('9ed512916a4dde9cbd3f444fa2a22a0d8935b66cdd204df18fbb35d023a04b95',
   'auto-refill: Inkling Mini student window 3/7, 2,416 draws, eight per never Mini-run P10 base case on fresh C3 packs, to supply Mini mistakes for correction',
   2416,36240000),
  ('e85015d53ccba961b3fc79edb4fe920af5818316003ceccca050924d74263c17',
   'auto-refill: Inkling Mini student window 4/7, 2,416 draws, eight per never Mini-run P10 and P8 base case on fresh C3 packs, to supply Mini mistakes for correction',
   2416,36240000),
  ('0b23f5383cc252d48aa9e8357059cafc19971020d3054e8d3364d22e38be76bc',
   'auto-refill: Inkling Mini student window 5/7, 2,416 draws, eight per never Mini-run P8 base case on fresh C3 packs, to supply Mini mistakes for correction',
   2416,36240000),
  ('7516989fb08f3ac634df3f596e9b43a1ababaa7b4da1f949334ce7eaf65232bb',
   'auto-refill: Inkling Mini student window 6/7, 2,416 draws, eight per never Mini-run P8 base case on fresh C3 packs, to supply Mini mistakes for correction',
   2416,36240000),
  ('150bcebcd159db6465f45a17a934ec0694285712fc2ff4c26d2c42eac675e69c',
   'auto-refill: Inkling Mini student window 7/7, 2,384 draws, eight per never Mini-run P8 base case on fresh C3 packs, to supply Mini mistakes for correction',
   2384,35760000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill:%'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('08fed4ecfe412929d79d939469f6f846f218f0badccb46418de109ea85473988',2416,36240000::bigint),
         ('72f0a5e9f6cad9e3bdc1ba6cc0af10f9afab3016047df5f1d7501f3b0049a2d0',2416,36240000::bigint),
         ('9ed512916a4dde9cbd3f444fa2a22a0d8935b66cdd204df18fbb35d023a04b95',2416,36240000::bigint),
         ('e85015d53ccba961b3fc79edb4fe920af5818316003ceccca050924d74263c17',2416,36240000::bigint),
         ('0b23f5383cc252d48aa9e8357059cafc19971020d3054e8d3364d22e38be76bc',2416,36240000::bigint),
         ('7516989fb08f3ac634df3f596e9b43a1ababaa7b4da1f949334ce7eaf65232bb',2416,36240000::bigint),
         ('150bcebcd159db6465f45a17a934ec0694285712fc2ff4c26d2c42eac675e69c',2384,35760000::bigint)))
     <> 7 THEN
    RAISE EXCEPTION 'approved 925 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
