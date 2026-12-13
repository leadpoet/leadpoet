-- Reasoning-off C1 base auto-refill windows, Dec 13 part B: 13,936 Qwen3.8-27B draws on
-- fresh C1 base ordinals 2400-2999 (new surfaces of the same 200 registered patterns).
--
-- Owner approval: Gavin, for the SN71 Dec 13 C1 base refill of at most 800 USD of subnet
-- emissions (worst-case original caps) across part A (945) and part B (946).
-- 6 owner opt-in auto-refill windows, 627.12 USD of original caps (subnet emissions) at
-- Qwen's unchanged 0.045 USD per-draw cap. Earlier windows used every existing Qwen cell.
-- The operator staged 75 C1 base packs with `prepare-v3 C1 --recommended-caps --repeats 8
-- --followups --ordinal-start 2400 --ordinal-count 600` for P9, P10 and P8: the same
-- six-teacher arms, routes and caps as the current C1 base packs, eight draws per case.
-- Only the Qwen draws are approved: P9 and P10 ordinals 2400-2999 (4,800 each) and P8
-- ordinals 2400-2941 (4,336), in that order (best expected off-mode pass rate first).
-- No other teacher's slot in these packs is approved, so no Kimi draw runs.
-- #1864 runs them reasoning off with its reasoning-on control: 12,578 off and 1,358
-- controls. c1_base_reasoning_lane is true for every draw.
-- A read-only arena_ops.classify_registered_draws check at about 01:15Z Dec 13 reported
-- every draw 'awaiting_native_registration': the packs register natively on their first
-- claim, which register_auto_refill_reserve_v1 (875) accepts.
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
  ('3c6c4ef5d68c449b116b045dddd405f812e83a200e8858c71cd7fd432211d9e2',
   'auto-refill: C1 base Dec 13 window B, reasoning-off lane, Qwen3.8-27B 1/6, 2,322 draws, fresh ordinals 2400-2999 (P9, P10, P8, current revisions)',
   2322,104490000),
  ('9b471145c7e6265e1ed4d45269c82aa4ca13859619278fa25fbfc22015eaee49',
   'auto-refill: C1 base Dec 13 window B, reasoning-off lane, Qwen3.8-27B 2/6, 2,323 draws, fresh ordinals 2400-2999 (P9, P10, P8, current revisions)',
   2323,104535000),
  ('d30848f69a87841c85653e821b4df3f9ef0696773aa910bb0841cf2c059ef5d3',
   'auto-refill: C1 base Dec 13 window B, reasoning-off lane, Qwen3.8-27B 3/6, 2,323 draws, fresh ordinals 2400-2999 (P9, P10, P8, current revisions)',
   2323,104535000),
  ('df2242cee089f1248a22b01deb10cb71e56b0fc974513f9681a154dc84e6d228',
   'auto-refill: C1 base Dec 13 window B, reasoning-off lane, Qwen3.8-27B 4/6, 2,322 draws, fresh ordinals 2400-2999 (P9, P10, P8, current revisions)',
   2322,104490000),
  ('908646cccd44e7fde2b0e8b76c41f79570114b636f9c4306911e6b08771542c5',
   'auto-refill: C1 base Dec 13 window B, reasoning-off lane, Qwen3.8-27B 5/6, 2,323 draws, fresh ordinals 2400-2999 (P9, P10, P8, current revisions)',
   2323,104535000),
  ('024c52598e1768ed50dc50a1872ce8dd8d1a2b80eae88ac6b1020bf9b6a005ac',
   'auto-refill: C1 base Dec 13 window B, reasoning-off lane, Qwen3.8-27B 6/6, 2,323 draws, fresh ordinals 2400-2999 (P9, P10, P8, current revisions)',
   2323,104535000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: C1 base Dec 13 window B, reasoning-off lane, %'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('3c6c4ef5d68c449b116b045dddd405f812e83a200e8858c71cd7fd432211d9e2',2322,104490000::bigint),
         ('9b471145c7e6265e1ed4d45269c82aa4ca13859619278fa25fbfc22015eaee49',2323,104535000::bigint),
         ('d30848f69a87841c85653e821b4df3f9ef0696773aa910bb0841cf2c059ef5d3',2323,104535000::bigint),
         ('df2242cee089f1248a22b01deb10cb71e56b0fc974513f9681a154dc84e6d228',2322,104490000::bigint),
         ('908646cccd44e7fde2b0e8b76c41f79570114b636f9c4306911e6b08771542c5',2323,104535000::bigint),
         ('024c52598e1768ed50dc50a1872ce8dd8d1a2b80eae88ac6b1020bf9b6a005ac',2323,104535000::bigint)))
     <> 6 THEN
    RAISE EXCEPTION 'approved 946 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
