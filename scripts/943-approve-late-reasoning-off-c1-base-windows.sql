-- Reasoning-off C1 base auto-refill windows, third Dec 12 batch: 25,018 draws on the
-- current P7-P10 revisions, filling the rest of the owner approval after 942.
--
-- Owner approval (Gavin, SUBNET desk, Dec 12) for about 40,000 more reasoning-off base
-- refill draws up to about 2,300 USD of subnet emissions. 942 took 14,678 draws (609.68
-- USD) in cells 936 did not draw. This batch drops that cell exclusion: a cell that 936
-- or 942 drew may take more draws, up to eight per cell counting theirs.
-- 12 owner opt-in auto-refill windows, 1,247.165 USD of original caps (subnet emissions);
-- with 942, 39,696 draws and 1,856.845 USD. #1864 runs them reasoning off with its
-- reasoning-on control (sha256(batch:slot) mod 10 == 0): 22,510 off and 2,508 controls.
-- Draws: current-revision C1 base packs registered in production; no job, selected slot,
-- route transfer or pending registered window (936 Kimi 2/2 and all of 942) touches a
-- draw; the teacher's standing route; the original cap within the recommended cap
-- (unchanged per draw); teachers whose route takes the off form (DeepSeek V4.1 Flash
-- 9,726, Nemotron 10,862, Kimi K3.1 Pro 3,949, Qwen3.8-27B 481). Kimi and Qwen have no more
-- untouched draws; DeepSeek V4 Pro has no untouched standing-route draw. No Mistral,
-- Inkling or anthropic draw.
-- Least-used model first; within a model, mixed-outcome cells, then never-attempted, then
-- all-pass cells; cells below 50% acceptance over two or more graded draws are left out;
-- two draws per cell first, then up to four and eight, counting 936 and 942 draws.
-- A read-only arena_ops.classify_registered_draws check at about 22:00Z Dec 12 classified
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
  ('217b7e9cd15a4872c5d969f47c3b882033e9aaa2b673aea68a3faabfa1da9b19',
   'auto-refill: C1 base late window, reasoning-off lane, DeepSeek Flash 1/4, 2,431 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   2431,60775000),
  ('1e2e96123653f90c8e918049b1afad50b12fb6b7258bb07384787b094dae5437',
   'auto-refill: C1 base late window, reasoning-off lane, Nemotron 1/4, 2,715 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   2715,67875000),
  ('5b05fdb570d15a7af23c722b5c7dd07cb3aba71d8f1312501b8bf0b1c525aa9f',
   'auto-refill: C1 base late window, reasoning-off lane, Kimi K3.1 Pro 1/3, 1,316 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   1316,236880000),
  ('28abf02d18eb4f29da7c3334839e07b13c996a0b4f6ecefa08c0080b003f4b89',
   'auto-refill: C1 base late window, reasoning-off lane, Qwen3.8-27B 1/1, 481 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   481,21645000),
  ('a735a22982af65b861ccf60a636e97a523d753fde5c3bc8593c4b35054be603a',
   'auto-refill: C1 base late window, reasoning-off lane, DeepSeek Flash 2/4, 2,432 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   2432,60800000),
  ('3458e0607b0be8a5f81a4e67caccb74437bea7e5df99b383160bc88c5158ef4c',
   'auto-refill: C1 base late window, reasoning-off lane, Nemotron 2/4, 2,716 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   2716,67900000),
  ('4f2dfa53641c62e9c30173171a655be3c5213bb3c4b694c3c7a511a378538842',
   'auto-refill: C1 base late window, reasoning-off lane, Kimi K3.1 Pro 2/3, 1,316 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   1316,236880000),
  ('819c70ab89bdab99f5e8e0c7a8548d8b81a36e26df0b21a630745af104edbcc8',
   'auto-refill: C1 base late window, reasoning-off lane, DeepSeek Flash 3/4, 2,431 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   2431,60775000),
  ('67de5fd775300d4f87c8ff0905af900dca7241769c8cf51b204ccbb60563089d',
   'auto-refill: C1 base late window, reasoning-off lane, Nemotron 3/4, 2,715 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   2715,67875000),
  ('636a5f67142ff3a2611edf4aee73ed9fff3d3004d572040a62afeb766c0c833c',
   'auto-refill: C1 base late window, reasoning-off lane, Kimi K3.1 Pro 3/3, 1,317 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   1317,237060000),
  ('d3f5cb07904b71b448ec114b8b4d67a622ad6790833ab93d731b4d47ee420ef6',
   'auto-refill: C1 base late window, reasoning-off lane, DeepSeek Flash 4/4, 2,432 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   2432,60800000),
  ('d5a34930419911a3c8102556d02801394ef9572620b0e3744d9e74252202b9f4',
   'auto-refill: C1 base late window, reasoning-off lane, Nemotron 4/4, 2,716 draws, at most 8 per cell with 936 and 942 (P7-P10, current revisions)',
   2716,67900000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base late window, reasoning-off lane,%'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('217b7e9cd15a4872c5d969f47c3b882033e9aaa2b673aea68a3faabfa1da9b19',2431,60775000::bigint),
         ('1e2e96123653f90c8e918049b1afad50b12fb6b7258bb07384787b094dae5437',2715,67875000::bigint),
         ('5b05fdb570d15a7af23c722b5c7dd07cb3aba71d8f1312501b8bf0b1c525aa9f',1316,236880000::bigint),
         ('28abf02d18eb4f29da7c3334839e07b13c996a0b4f6ecefa08c0080b003f4b89',481,21645000::bigint),
         ('a735a22982af65b861ccf60a636e97a523d753fde5c3bc8593c4b35054be603a',2432,60800000::bigint),
         ('3458e0607b0be8a5f81a4e67caccb74437bea7e5df99b383160bc88c5158ef4c',2716,67900000::bigint),
         ('4f2dfa53641c62e9c30173171a655be3c5213bb3c4b694c3c7a511a378538842',1316,236880000::bigint),
         ('819c70ab89bdab99f5e8e0c7a8548d8b81a36e26df0b21a630745af104edbcc8',2431,60775000::bigint),
         ('67de5fd775300d4f87c8ff0905af900dca7241769c8cf51b204ccbb60563089d',2715,67875000::bigint),
         ('636a5f67142ff3a2611edf4aee73ed9fff3d3004d572040a62afeb766c0c833c',1317,237060000::bigint),
         ('d3f5cb07904b71b448ec114b8b4d67a622ad6790833ab93d731b4d47ee420ef6',2432,60800000::bigint),
         ('d5a34930419911a3c8102556d02801394ef9572620b0e3744d9e74252202b9f4',2716,67900000::bigint)))
     <> 12 THEN
    RAISE EXCEPTION 'approved 943 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
