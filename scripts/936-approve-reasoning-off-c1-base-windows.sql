-- Reasoning-off C1 base auto-refill windows: 20,000 draws on the current P7-P10 revisions.
--
-- Since #1864 a standing C1 base draw whose teacher route accepts the off form runs with
-- reasoning off at run time, and about one draw in ten (sha256(batch:slot) mod 10 == 0)
-- keeps the frozen 'low' effort as a reasoning-on control. The gateway workers run #1864
-- since 07:20Z Dec 12, so existing packs need no new manifests. Approve 9 owner opt-in
-- auto-refill windows with 20,000 untouched, registered draws (1,140 USD of original caps,
-- subnet emissions): 18,050 lane draws reasoning off and 1,950 controls.
-- Draws: current-revision C1 base packs only; the teacher's standing route; the original
-- cap within the recommended cap; teachers whose route takes the off form (DeepSeek V4.1
-- Flash 7,500, Nemotron 7,500, Kimi K3.1 Pro 4,000, Qwen3.8-27B 1,000). DeepSeek V4 Pro has
-- no untouched standing-route draw left. No Mistral, Inkling or anthropic draw.
-- Least-used model first; within a model, cells with both passes and failures first, then
-- never-attempted cells, then all-pass cells; cells below 50% acceptance over two or more
-- graded draws are left out; at most two draws per cell (Qwen up to four).
-- Flash and Kimi sit in their own windows because a route on provider hold makes a whole
-- window wait; the 878 rule skips a held window and tries the next one.
-- A read-only arena_ops.classify_registered_draws check at about 08:20Z Dec 12 classified
-- every draw 'add' (Kimi 'provider_hold' during a short route backoff).
-- The private receipts are in the collection gateway's research-receipts directory; the
-- owner registers each with arena_ops.register_auto_refill_reserve_v1 (875).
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
  ('20e1f88497c85ea982259d07763fe40ddb3d06483f7613d237327040c5f56789',
   'auto-refill: C1 base window, reasoning-off lane, DeepSeek Flash 1/3, 2,500 draws on mixed-outcome then all-pass cells (P7-P10, current revisions)',
   2500,62500000),
  ('c23e38731ee7c10b5314aa2a68a7220e751a34771792547b18783decab6c2dc0',
   'auto-refill: C1 base window, reasoning-off lane, Nemotron 1/3, 2,500 draws on mixed-outcome then all-pass cells (P7-P10, current revisions)',
   2500,62500000),
  ('0c69a16413a600917619f88a9c2df19d9abd877f530001923fdead698e64051f',
   'auto-refill: C1 base window, reasoning-off lane, Kimi K3.1 Pro 1/2, 2,000 draws on mixed-outcome then never-attempted cells (P7-P10, current revisions)',
   2000,360000000),
  ('8d0b40bbbb1ac6fe232394825c5b47023c376a1ad0968b486f1b3223dd924a0d',
   'auto-refill: C1 base window, reasoning-off lane, Qwen3.8-27B 1/1, 1,000 draws on mixed-outcome then all-pass cells (P7-P10, current revisions)',
   1000,45000000),
  ('7f1c8f3995821b7b9c877c2ff9e21384dacdd1b74709c80e45cc0796099d46a7',
   'auto-refill: C1 base window, reasoning-off lane, DeepSeek Flash 2/3, 2,500 draws on all-pass cells (P7-P10, current revisions)',
   2500,62500000),
  ('f395ae503d8876e57745c9f61a98e33020794593eb891fca1417a71f852202aa',
   'auto-refill: C1 base window, reasoning-off lane, Nemotron 2/3, 2,500 draws on all-pass cells (P7-P10, current revisions)',
   2500,62500000),
  ('2f39c0e5299b6c1ef714079e3599884f900a9849f7cb61db698a54e1b0793c24',
   'auto-refill: C1 base window, reasoning-off lane, Kimi K3.1 Pro 2/2, 2,000 draws on never-attempted then all-pass cells (P7-P10, current revisions)',
   2000,360000000),
  ('cf802d4d4999f1ece6bb7b782968a52a18bfd60339a8a8e331a3a35ae85cde03',
   'auto-refill: C1 base window, reasoning-off lane, DeepSeek Flash 3/3, 2,500 draws on all-pass cells (P7-P10, current revisions)',
   2500,62500000),
  ('b1bee61faa4a879800f03435666477b759c9c489a5a78f253fe85eea13ebac30',
   'auto-refill: C1 base window, reasoning-off lane, Nemotron 3/3, 2,500 draws on all-pass cells (P7-P10, current revisions)',
   2500,62500000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base window, reasoning-off lane,%'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('20e1f88497c85ea982259d07763fe40ddb3d06483f7613d237327040c5f56789',2500,62500000::bigint),
         ('c23e38731ee7c10b5314aa2a68a7220e751a34771792547b18783decab6c2dc0',2500,62500000::bigint),
         ('0c69a16413a600917619f88a9c2df19d9abd877f530001923fdead698e64051f',2000,360000000::bigint),
         ('8d0b40bbbb1ac6fe232394825c5b47023c376a1ad0968b486f1b3223dd924a0d',1000,45000000::bigint),
         ('7f1c8f3995821b7b9c877c2ff9e21384dacdd1b74709c80e45cc0796099d46a7',2500,62500000::bigint),
         ('f395ae503d8876e57745c9f61a98e33020794593eb891fca1417a71f852202aa',2500,62500000::bigint),
         ('2f39c0e5299b6c1ef714079e3599884f900a9849f7cb61db698a54e1b0793c24',2000,360000000::bigint),
         ('cf802d4d4999f1ece6bb7b782968a52a18bfd60339a8a8e331a3a35ae85cde03',2500,62500000::bigint),
         ('b1bee61faa4a879800f03435666477b759c9c489a5a78f253fe85eea13ebac30',2500,62500000::bigint)))
     <> 9 THEN
    RAISE EXCEPTION 'approved 936 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
