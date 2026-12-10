-- Re-queue repeated C1 base work behind the correction windows, capped at four draws.
--
-- 915 withdrew the unissued first-priority draws of the 48 C1 base frontier windows
-- (876), which repeat each case and model up to eight times. Approve 6 owner opt-in
-- auto-refill windows with 13,829 of those draws (1,996.39 USD of original caps): for each
-- case and model, the lowest unissued repeats until four draws have been issued or
-- selected. Repeats five to eight stay unselected. The 878 rule runs every correction
-- window first, so these windows start only after the correction windows are used.
-- The private receipts stay in the collection gateway's research-receipts directory;
-- the owner registers each exact receipt with arena_ops.register_auto_refill_reserve_v1.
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
  ('500bcb0eb9c3a4fe04a4de1d387966248643f68072962fa2106d8188b010df04',
   'auto-refill: capped C1 base window 1/6, at most four draws per case and model from the 915 withdrawal, behind correction windows (P7-P10, current revisions)',
   2305,340355000),
  ('e90dc1372772afd64725b0bccb6c9298fea0a99dda49b0ab2653bdbcd15b8f73',
   'auto-refill: capped C1 base window 2/6, at most four draws per case and model from the 915 withdrawal, behind correction windows (P7-P10, current revisions)',
   2305,337750000),
  ('d88480d995b954d655902824eec6ebef7c348d60277246b4419359357c5b66c7',
   'auto-refill: capped C1 base window 3/6, at most four draws per case and model from the 915 withdrawal, behind correction windows (P7-P10, current revisions)',
   2305,330630000),
  ('705482756db1b3ccd5c95a5864265438280f9109afaa5f84bffe2add34397b7a',
   'auto-refill: capped C1 base window 4/6, at most four draws per case and model from the 915 withdrawal, behind correction windows (P7-P10, current revisions)',
   2305,325900000),
  ('65fd7879f0a6e38772afa0b7f06e97d537b26f130ce69211cd914907b9c377e3',
   'auto-refill: capped C1 base window 5/6, at most four draws per case and model from the 915 withdrawal, behind correction windows (P7-P10, current revisions)',
   2305,315395000),
  ('dfca771d997c31d7e2403910f7663b741ff69860ebd8b66de739786186b36bb9',
   'auto-refill: capped C1 base window 6/6, at most four draws per case and model from the 915 withdrawal, behind correction windows (P7-P10, current revisions)',
   2304,346360000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes s
       WHERE s.enabled AND s.purpose LIKE 'auto-refill: capped C1 base window%'
         AND (s.scope_sha256,s.slot_count,s.max_spend_microusd) IN (VALUES
         ('500bcb0eb9c3a4fe04a4de1d387966248643f68072962fa2106d8188b010df04',2305,340355000::bigint),
         ('e90dc1372772afd64725b0bccb6c9298fea0a99dda49b0ab2653bdbcd15b8f73',2305,337750000::bigint),
         ('d88480d995b954d655902824eec6ebef7c348d60277246b4419359357c5b66c7',2305,330630000::bigint),
         ('705482756db1b3ccd5c95a5864265438280f9109afaa5f84bffe2add34397b7a',2305,325900000::bigint),
         ('65fd7879f0a6e38772afa0b7f06e97d537b26f130ce69211cd914907b9c377e3',2305,315395000::bigint),
         ('dfca771d997c31d7e2403910f7663b741ff69860ebd8b66de739786186b36bb9',2304,346360000::bigint)))
     <> 6 THEN
    RAISE EXCEPTION 'approved capped C1 windows differ';
  END IF;
END
$reserve_check$;
COMMIT;
