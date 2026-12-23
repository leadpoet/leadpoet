-- Card 468. Enable only three verified two-workflow scopes for native selection.
-- No new draws, dispatch, claims or changes to parent attempts or bills.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $release$
DECLARE
  keys text[]; ids text[]; changed integer;
BEGIN
  WITH openings(scope_sha256,batch_id,n,cap) AS (VALUES
    ('7002ac9aec8cd546b3ee3d4353e5fa5b701a2aea3fdff84bd73457aa46c6b3bd', 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609', 3, 7210),
    ('9c0f9f43308464b560f88e23937c361923a7093c257d8d0ead604721337fc09d', 'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966', 10, 6582),
    ('dbffd1a0ab38f5daf525e7e0983958718a0b557127d94e2d7caf1784f0bd9b58', 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246', 8, 242322))
  SELECT array_agg(o.scope_sha256),array_agg(o.batch_id) INTO keys,ids
    FROM openings o JOIN arena_ops.approved_scopes a USING(scope_sha256)
   WHERE a.slot_count=2 AND a.max_spend_microusd=o.cap
     AND a.purpose=format('Sales 1000 recovery32 disabled group %s opening',o.n);
  IF cardinality(keys) IS DISTINCT FROM 3
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 recovery32 disabled group %')<>11
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 recovery32 disabled group %')<>736228
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 recovery32 disabled group %'
                   AND enabled AND NOT scope_sha256=ANY(keys))
     OR EXISTS (SELECT FROM arena_ops.priority_audit p JOIN arena_ops.approved_scopes a USING(scope_sha256)
                 WHERE a.purpose LIKE 'Sales 1000 recovery32 disabled group %')
     OR EXISTS (SELECT FROM public.collection_selected_slots JOIN public.collection_evaluation_recovery_links USING(batch_id))
     OR EXISTS (SELECT FROM public.collection_jobs JOIN public.collection_evaluation_recovery_links USING(batch_id))
  THEN RAISE EXCEPTION 'Recovery selection, scope or ownership changed'; END IF;

  IF (SELECT count(*) FROM public.collection_evaluation_recovery_links)<>32
     OR (SELECT count(*) FROM public.collection_evaluation_recovery_links l
         JOIN public.collection_jobs j ON j.job_id=l.parent_job_id AND j.batch_id=l.parent_batch_id AND j.slot=l.parent_slot
         JOIN public.collection_calls c ON c.job_id=j.job_id AND c.request_id='eval-0'
         JOIN public.collection_call_receipts r ON r.job_id=c.job_id AND r.request_id=c.request_id
         JOIN public.collection_vault_dispatches d ON d.job_id=c.job_id AND d.request_id=c.request_id
         WHERE l.batch_id=ANY(ids) AND l.slot IN (0,1) AND l.first_recovery_turn=0
           AND j.status='failed' AND j.attempt=l.parent_attempt AND l.parent_attempt=1
           AND r.http_status=CASE WHEN j.model='mistralai/mistral-5-nano' THEN 404 ELSE 429 END
           AND c.request_hash=l.parent_request_hash AND r.cost_microusd IS NULL
           AND d.receipt#>>'{document,request_sha256}'=c.request_hash
           AND d.receipt#>>'{document,response_sha256}'=r.response_hash
           AND d.receipt#>>'{document,standing_job}'=j.job_id::text
           AND d.receipt#>>'{document,standing_request}'=c.request_id
           AND d.receipt#>>'{document,response_status}'=r.http_status::text)<>6
     OR EXISTS (SELECT FROM unnest(ids) b WHERE NOT EXISTS (
          SELECT FROM public.collection_evaluation_release_v1(b)))
     OR NOT EXISTS (SELECT FROM pg_proc WHERE pronamespace='public'::regnamespace
          AND proname='collection_governed_claim_v1' AND strpos(prosrc,'sales_recovery_link')>0)
  THEN RAISE EXCEPTION 'Missing original evidence or recovery guards'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(keys) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed NOT IN (0,3) THEN RAISE EXCEPTION 'Recovery scopes partially enabled'; END IF;
END
$release$;
COMMIT;
