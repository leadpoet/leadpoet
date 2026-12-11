-- Inkling Mini student windows on fresh C3 brief and review packs, approved by Gavin on Dec 11 UTC.
--
-- Approve 14 owner opt-in auto-refill windows with 33,536 draws (503.04 USD of original
-- provider caps at 0.015 USD per draw; 653.95 USD of reward targets at 1.30x). Mini jobs have
-- settled at about 0.0021 USD on P10 brief, 0.0009 on P9 review and 0.0015 on P10 review, so
-- about 48 USD of provider cost (about 63 USD of rewards) is expected before corrections.
-- The operator staged 174 hosted C3 packs in three runs of `prepare-v3 C3 --student-model
-- thinkingmachines/inkling-2-mini --recommended-caps --followups --all-variants
-- --ordinal-parity all`, each with --start-pack set so that no base pack was published:
-- P10 brief and P10 review ordinals 1157-1199 and 1200-2399 (1,243 cases each), and P9
-- review only, ordinals 694-2399 (1,706 cases); eight draws each. The staging tool refuses
-- a slot with the same registry revision, case, model and repeat among the gateway's
-- offers, and it refused none.
-- Across all graded Mini runs to Dec 11, Mini failed 64% of 3,371 P10 brief runs, 63% of
-- 3,591 P9 review runs and 52% of 3,369 P10 review runs, against 11-12% on the base packs
-- of 925, so about 20,000 failed runs are expected. The --followups watcher stages C4
-- correction packs for failed cases, at most three per case.
-- A read-only arena_ops.classify_registered_draws dry run at about 04:58Z Dec 11 reported
-- every draw 'awaiting_native_registration': the packs register natively on their first
-- claim, which register_auto_refill_reserve_v1 (875) accepts.
-- The private receipts carry the scope label 926-mini-brief-review-window-N-of-14: they
-- were hashed before 926 was taken by another migration, and the label is inside the hash.
-- Windows run P10 brief, then P9 review, then P10 review. The 878 rule runs non-correction
-- windows oldest first, so these follow 925. No window holds a P8 draw, so a
-- qualification-only refill pass (883, 884) skips all 14.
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
  ('3847543a1ec4f623b2f381e1ce104b3f92a780b13a2c44e6ba4c0b0095107425',
   'auto-refill: Inkling Mini brief and review window 1/14, 2,352 draws, eight per fresh P10 brief case on new C3 packs, to supply Mini mistakes for correction',
   2352,35280000),
  ('d86bec5698386332a33ff1723424e5b1e953f0c6903c322b3cae0013c1725f4b',
   'auto-refill: Inkling Mini brief and review window 2/14, 2,400 draws, eight per fresh P10 brief case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('5d0570f0ff0e088cf8eb10b1a5f48dc2c550669dd72defc9415130c5e6b6759b',
   'auto-refill: Inkling Mini brief and review window 3/14, 2,400 draws, eight per fresh P10 brief case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('ce2633b8fc9647e3285b348243918e5f184511341f385ece65211767aff3ccd6',
   'auto-refill: Inkling Mini brief and review window 4/14, 2,400 draws, eight per fresh P10 brief case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('50e9e49fca0b82e77a26431db26645e749b949abadec00d038e355ebe0122d3e',
   'auto-refill: Inkling Mini brief and review window 5/14, 2,400 draws, eight per fresh P10 brief and P9 review case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('ab910787ee27df14ccdb2de2e7393be49e57c6e73a6b44511b2673c312b7e6fc',
   'auto-refill: Inkling Mini brief and review window 6/14, 2,400 draws, eight per fresh P9 review case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('25486a4d5a5f8702a61e60ee808a0c9acbd093594ab903799100f984f9535010',
   'auto-refill: Inkling Mini brief and review window 7/14, 2,400 draws, eight per fresh P9 review case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('4ba861972bf5d11c9f271f887b50a56a3c52776267be2c67b7b96b7b767dc556',
   'auto-refill: Inkling Mini brief and review window 8/14, 2,400 draws, eight per fresh P9 review case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('96033ddc075863e7f8d59af78a4d6d07dd093990d6de3189cc737f739951275e',
   'auto-refill: Inkling Mini brief and review window 9/14, 2,400 draws, eight per fresh P9 review case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('42d81daceb23fbfb6cf288bb9fa3974641ef2ad60919da4e1790906a5368817b',
   'auto-refill: Inkling Mini brief and review window 10/14, 2,392 draws, eight per fresh P9 review and P10 review case on new C3 packs, to supply Mini mistakes for correction',
   2392,35880000),
  ('a7019f9fd7107d19ae9dc8b34eae4c2b6e2ea8cb9c69a3a7694a451645c6dc0d',
   'auto-refill: Inkling Mini brief and review window 11/14, 2,400 draws, eight per fresh P10 review case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('5bb4e13c68ef36c61553c92d8a58900474b0e0a31795499c4bc33b02ffab5e57',
   'auto-refill: Inkling Mini brief and review window 12/14, 2,400 draws, eight per fresh P10 review case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('3f00d547adc74076ac9129109e79a4f440bd721cb763ef52f73c38576b76ef0f',
   'auto-refill: Inkling Mini brief and review window 13/14, 2,400 draws, eight per fresh P10 review case on new C3 packs, to supply Mini mistakes for correction',
   2400,36000000),
  ('1caf37db9808be5e49efe90a80f7709e6f1bca0e495dac848718a2007d7d3170',
   'auto-refill: Inkling Mini brief and review window 14/14, 2,392 draws, eight per fresh P10 review case on new C3 packs, to supply Mini mistakes for correction',
   2392,35880000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill:%'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('3847543a1ec4f623b2f381e1ce104b3f92a780b13a2c44e6ba4c0b0095107425',2352,35280000::bigint),
         ('d86bec5698386332a33ff1723424e5b1e953f0c6903c322b3cae0013c1725f4b',2400,36000000::bigint),
         ('5d0570f0ff0e088cf8eb10b1a5f48dc2c550669dd72defc9415130c5e6b6759b',2400,36000000::bigint),
         ('ce2633b8fc9647e3285b348243918e5f184511341f385ece65211767aff3ccd6',2400,36000000::bigint),
         ('50e9e49fca0b82e77a26431db26645e749b949abadec00d038e355ebe0122d3e',2400,36000000::bigint),
         ('ab910787ee27df14ccdb2de2e7393be49e57c6e73a6b44511b2673c312b7e6fc',2400,36000000::bigint),
         ('25486a4d5a5f8702a61e60ee808a0c9acbd093594ab903799100f984f9535010',2400,36000000::bigint),
         ('4ba861972bf5d11c9f271f887b50a56a3c52776267be2c67b7b96b7b767dc556',2400,36000000::bigint),
         ('96033ddc075863e7f8d59af78a4d6d07dd093990d6de3189cc737f739951275e',2400,36000000::bigint),
         ('42d81daceb23fbfb6cf288bb9fa3974641ef2ad60919da4e1790906a5368817b',2392,35880000::bigint),
         ('a7019f9fd7107d19ae9dc8b34eae4c2b6e2ea8cb9c69a3a7694a451645c6dc0d',2400,36000000::bigint),
         ('5bb4e13c68ef36c61553c92d8a58900474b0e0a31795499c4bc33b02ffab5e57',2400,36000000::bigint),
         ('3f00d547adc74076ac9129109e79a4f440bd721cb763ef52f73c38576b76ef0f',2400,36000000::bigint),
         ('1caf37db9808be5e49efe90a80f7709e6f1bca0e495dac848718a2007d7d3170',2392,35880000::bigint)))
     <> 14 THEN
    RAISE EXCEPTION 'approved 927 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
