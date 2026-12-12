-- A second correction auto-refill window: the never-attempted Inkling mistakes staged
-- with reasoning-off teacher arms since 935.
--
-- Since #1861 (deployed about 03:40Z Dec 12), new C4 packs freeze reasoning effort
-- 'none' for teachers whose route can turn reasoning off, so their outputs can train.
-- 3141 current-revision Inkling Mini mistakes (P9 review, P10 brief and review), staged
-- after 03:40Z Dec 12 and not in the 935 window, have no released repair and no claimed,
-- selected or approved draw. Approve one owner opt-in auto-refill correction window with
-- one draw per mistake, chosen by the rescue rule: an eligible teacher on its standing
-- route, the original cap within the recommended cap, least-used model first, here only
-- among the reasoning-off arms (Qwen3.8-27B 1976, Kimi K3.1 Pro 583, DeepSeek V4 Pro 582;
-- 252.06 USD of original caps). No Mistral or Flash draw. A read-only
-- arena_ops.classify_registered_draws check at about 17:45Z classified every draw
-- 'awaiting_native_registration': no pack has been claimed, and the first claim
-- registers its frozen manifest. Older reasoning-on packs stay excluded.
-- The private receipt is in the collection gateway's research-receipts directory; the
-- owner registers it with arena_ops.register_auto_refill_reserve_v1 (875).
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

INSERT INTO arena_ops.approved_scopes
  (scope_sha256,purpose,slot_count,max_spend_microusd)
VALUES
  ('fce18f97e9eb913778eb7e44a9d34ab59fca8126b8cd49cc99c5163c3cb7c304',
   'auto-refill: correction window, 3141 reasoning-off draws, one per never-attempted Inkling Mini mistake staged after 03:40Z Dec 12 outside 935, no released repair (P9-P10)',
   3141,252060000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF NOT EXISTS (SELECT FROM arena_ops.approved_scopes s
                  WHERE s.enabled AND s.purpose LIKE 'auto-refill: correction%'
                    AND s.scope_sha256='fce18f97e9eb913778eb7e44a9d34ab59fca8126b8cd49cc99c5163c3cb7c304'
                    AND s.slot_count=3141 AND s.max_spend_microusd=252060000) THEN
    RAISE EXCEPTION 'approved correction window differs';
  END IF;
END
$reserve_check$;
COMMIT;
