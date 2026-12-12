-- Reasoning-off C1 base auto-refill windows, second Dec 12 batch: 14,678 draws on the
-- current P7-P10 revisions, in cells that 936 did not draw.
--
-- The 936 windows run out on the evening of Dec 12. Owner approval (Gavin, SUBNET desk,
-- Dec 12) for about 40,000 more reasoning-off base refill draws up to about 2,300 USD of
-- subnet emissions. The selection is 936's, with every (scenario, teacher) cell that 936
-- drew left out, so only 14,678 draws remain: 7 owner opt-in auto-refill windows,
-- 609.68 USD of original caps (subnet emissions). #1864 runs them reasoning off with
-- its reasoning-on control (sha256(batch:slot) mod 10 == 0): 13,222 off and 1,456 controls.
-- Draws: current-revision C1 base packs registered in production; no job, selected slot,
-- route transfer or pending registered window touches a draw; the teacher's standing
-- route; the original cap within the recommended cap (unchanged per draw); teachers whose
-- route takes the off form (DeepSeek V4.1 Flash 7,124, Nemotron 5,988, Kimi K3.1 Pro
-- 1,566). Qwen3.8-27B has no untouched draw outside 936's cells, and DeepSeek V4 Pro has
-- no untouched standing-route draw. No Mistral, Inkling or anthropic draw.
-- Least-used model first; within a model, mixed-outcome cells, then never-attempted, then
-- all-pass cells; cells below 50% acceptance over two or more graded draws are left out;
-- two draws per cell first, then up to four and eight as cells run out.
-- A read-only arena_ops.classify_registered_draws check at about 20:25Z Dec 12 classified
-- every draw 'add'. The private receipts are in the collection gateway's research-receipts
-- directory; the owner registers each with arena_ops.register_auto_refill_reserve_v1 (875).
-- Signed caps, prices, the epoch governor, 1.30x rewards, grading and payment are unchanged.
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
  ('baa3054378b37f8ba28841b7821a307903dd24d18860452c87b4f126a93f1ebc',
   'auto-refill: C1 base evening window, reasoning-off lane, DeepSeek Flash 1/3, 2,374 draws on all-pass cells not drawn by 936 (P7-P10, current revisions)',
   2374,59350000),
  ('5c84355f6a251ffb0137b7cdba5c2136cf3712119b91a3947ae9eb715ae5ac72',
   'auto-refill: C1 base evening window, reasoning-off lane, Nemotron 1/3, 1,996 draws on all-pass cells not drawn by 936 (P7-P10, current revisions)',
   1996,49900000),
  ('2db050286d27c1114ccbae797ddaf1f46da2785d2fd2fad00707b3a272d27d49',
   'auto-refill: C1 base evening window, reasoning-off lane, Kimi K3.1 Pro 1/1, 1,566 draws on mixed-outcome then all-pass cells not drawn by 936 (P7-P10, current revisions)',
   1566,281880000),
  ('0fa25bbc79e2d15294a5db965b605628164e1c562c520a9212529897bd2a33fa',
   'auto-refill: C1 base evening window, reasoning-off lane, DeepSeek Flash 2/3, 2,375 draws on all-pass cells not drawn by 936 (P7-P10, current revisions)',
   2375,59375000),
  ('5c05467ad444941e5088d648774913abb742c04ecd79a52e70d91a354e14665c',
   'auto-refill: C1 base evening window, reasoning-off lane, Nemotron 2/3, 1,996 draws on all-pass cells not drawn by 936 (P7-P10, current revisions)',
   1996,49900000),
  ('30cbb8940fe90114ede8ebabe60ef7a2558c735da0d3f6e828086691b15079cf',
   'auto-refill: C1 base evening window, reasoning-off lane, DeepSeek Flash 3/3, 2,375 draws on all-pass cells not drawn by 936 (P7-P10, current revisions)',
   2375,59375000),
  ('3645b193a19c89154c9496e82db0b9230319ac3e20f0cddea465f044985948b1',
   'auto-refill: C1 base evening window, reasoning-off lane, Nemotron 3/3, 1,996 draws on all-pass cells not drawn by 936 (P7-P10, current revisions)',
   1996,49900000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base evening window, reasoning-off lane,%'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('baa3054378b37f8ba28841b7821a307903dd24d18860452c87b4f126a93f1ebc',2374,59350000::bigint),
         ('5c84355f6a251ffb0137b7cdba5c2136cf3712119b91a3947ae9eb715ae5ac72',1996,49900000::bigint),
         ('2db050286d27c1114ccbae797ddaf1f46da2785d2fd2fad00707b3a272d27d49',1566,281880000::bigint),
         ('0fa25bbc79e2d15294a5db965b605628164e1c562c520a9212529897bd2a33fa',2375,59375000::bigint),
         ('5c05467ad444941e5088d648774913abb742c04ecd79a52e70d91a354e14665c',1996,49900000::bigint),
         ('30cbb8940fe90114ede8ebabe60ef7a2558c735da0d3f6e828086691b15079cf',2375,59375000::bigint),
         ('3645b193a19c89154c9496e82db0b9230319ac3e20f0cddea465f044985948b1',1996,49900000::bigint)))
     <> 7 THEN
    RAISE EXCEPTION 'approved 942 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
