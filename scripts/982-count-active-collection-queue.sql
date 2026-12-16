-- Read-side only. Keep the full selection and signed receipt totals for replay.
-- Queue depth excludes retired panels, release gates requiring human review,
-- and approved receipt members that have not been selected.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';

-- Private to the two existing readers. Match the worker's immutable zero-width
-- batch IDs (checked against _evaluation_waves in CI). Temporary cooldowns and
-- future waves are still queued. Never infer retirement from an absent hint.
CREATE OR REPLACE FUNCTION arena_ops.collection_queue_pending_v1(members jsonb, park_flash boolean)
RETURNS TABLE(queued bigint, retired bigint, review bigint, unselected bigint,
              parked bigint, excluded jsonb, active_packs jsonb)
LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $pending$
 -- Keep the global anti-join out of the per-receipt plan. A receipt
 -- checks only its own slots, even with a cached generic plan.
 WITH waiting AS MATERIALIZED (
   SELECT s.batch_id,s.slot,true AS selected FROM public.collection_selected_slots s
   WHERE members IS NULL AND NOT EXISTS (
     SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)
       AND j.mode='live' AND j.network='finney' AND j.netuid=71)
   UNION ALL
   SELECT m.batch_id,m.slot,s.slot IS NOT NULL
   FROM jsonb_array_elements(members) e(item)
   CROSS JOIN LATERAL (SELECT item->>0 AS batch_id,(item->>1)::bigint AS slot) m
   LEFT JOIN public.collection_selected_slots s USING(batch_id,slot)
   WHERE NOT EXISTS (
     SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(m.batch_id,m.slot)
       AND j.mode='live' AND j.network='finney' AND j.netuid=71 OFFSET 0)
 ), pending AS MATERIALIZED (
   SELECT w.*,b.models->>w.slot::int AS model,w.batch_id IN (
     'pool-02abe1e56c7ad504e72231c199a5f3985f59c6e046d660d5493d5269a542b5d1',
     'pool-038100f43542b526af4290e97f3c97d9b7dc1f8119602a2be2c11b1fbaa1a3d0',
     'pool-103d44ceb5164db9907715929798a3783192fc56c56188a345607fda3ca887c3',
     'pool-2ebcf9f4ee31b7326a5d38f181db49fd8e91effdf0bda0ed083f53de5ae7cbdd',
     'pool-31e0dbb9839e216de5299f6282190fa93d97f735d53e5dd66ca2b40b861a03e8',
     'pool-3bb0450c9b895b7c2d8e14f073c82a5c67314417e5926d336d3a9d47ea53435e',
     'pool-60822a4659eb71458041003014fab8b6358e8d86b14b973c1b5287971e23abc9',
     'pool-660559d719d7f6ab73e337dc951ab01f315d96cfbf84b37bfdc4cdbbd661df94',
     'pool-70f11540f14c6015ee0d416ff59f10f977d0e3080f2df94dedc41c6a0fa491ca',
     'pool-8f887f6bc2387430a199412479199e39e05f3e649e55b6855cdb997591b03e23',
     'pool-a3ab46b71c4500fe7b60e3340340151b77c8a14421a242973f8760c07a92a2ba',
     'pool-abb9e95389a9204baad5a89ca83e3a220c3518a898d6ae15430ad7f842eee09a',
     'pool-b4e992855f85d56d6c56cdcb5ef9375e59049c92e3b7da08e533cfded3eb136e',
     'pool-bd586382e54a677d39ec2d186b097b67ac5d00f7d44e96e9251d2876f42ea404',
     'pool-bfd9b2f568f7139d212cd1ece698d3fe3710037403e85a062162bb438665817d',
     'pool-ccaa8ebf8a38a0b23f05eb02a6022f79de987bb033693da35bbd75ee5ddf8ca8',
     'pool-daa04adcad98bc83ab79ede57b71fa77fe01db22fbbbac152f44bd26584487aa',
     'pool-dc4100cc5313f762ab3ee4708570200c298ef99416b5d69779b91714edc39e91',
     'pool-e78384c98b4dbd75eeee8fe50811aff22308b0669c83ed3033e62eb179eec605',
     'pool-f00e2fa7009f4cad753c9c3bf0b885f7c0e5ee04e537ae59bbb92e81387ccab8',
     'pool-f7cf3a33eb2951ce3c1cc7ff5997d9b88d34eb51595153d4c20007223740d6f5',
     'pool-f89710c941b7aa5523ffd82b3d1aacba1a37c36b397ba88dc356e844d8bfd984'
   ) AS retired_batch
   FROM waiting w LEFT JOIN public.collection_batches b USING(batch_id)
 ), needs_review AS MATERIALIZED (
   SELECT e.batch_id,r.model FROM (
     SELECT DISTINCT p.batch_id FROM pending p JOIN public.collection_evaluation_rosters USING(batch_id)
     WHERE p.selected AND NOT p.retired_batch
   ) e CROSS JOIN LATERAL public.collection_evaluation_release_v1(e.batch_id) r
   WHERE r.reason='probe_failed_review'
 ), classified AS (
   SELECT p.*,CASE WHEN p.retired_batch THEN 'retired'
                   WHEN NOT p.selected THEN 'unselected'
                   WHEN r.batch_id IS NOT NULL THEN 'review' END AS exclusion
   FROM pending p LEFT JOIN needs_review r USING(batch_id,model)
 )
 SELECT count(*) FILTER (WHERE exclusion IS NULL),
        count(*) FILTER (WHERE exclusion='retired'),
        count(*) FILTER (WHERE exclusion='review'),
        count(*) FILTER (WHERE exclusion='unselected'),
        count(*) FILTER (WHERE exclusion IS NULL AND park_flash AND model='deepseek/deepseek-v4.1-flash-1017'),
        coalesce(jsonb_object_agg(batch_id||':'||slot,true) FILTER (WHERE exclusion IS NOT NULL),'{}'),
        coalesce(jsonb_object_agg(batch_id,true) FILTER (WHERE exclusion IS NULL),'{}')
 FROM classified
$pending$;
ALTER FUNCTION arena_ops.collection_queue_pending_v1(jsonb,boolean) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.collection_queue_pending_v1(jsonb,boolean) FROM PUBLIC;

-- Pin 847 before editing its two count projections. Preserve the exact receipt
-- validation, fallback mode, historical jobs, ownership and caller privileges.
DO $patch$
DECLARE
  item record;
  src text;
  attrs jsonb;
  digest text;
  projected constant text := $projection$
    'queued_slots',q.queued,
    'retired_slots',q.retired,
    'review_slots',q.review,
    'unselected_slots',q.unselected,$projection$;
BEGIN
  IF EXISTS (SELECT FROM pg_proc p, LATERAL aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
             WHERE p.oid='arena_ops.collection_queue_pending_v1(jsonb,boolean)'::regprocedure
               AND a.grantee<>p.proowner) THEN RAISE EXCEPTION 'queue helper exposed'; END IF;
  FOR item IN SELECT * FROM (VALUES
    ('public.collection_queue_status_v1()'::regprocedure,
     '188257550ad62057947564e134d89bca841df525ace00d8730e9530923401e5d','31f2e51d94986e4be8e7bb4513c355caf5e842e5d5382656fb1a7441d73e4457',true),
    ('public.collection_queue_scope_status_v1(text)'::regprocedure,
     'f8e9bc39813f2733c322d185fdef9ea3c2df168c8fd3ae2fc5dcf5358bf23aad','35107f9c3a6f02a748bbba0ccbd11b0877e981aca8d14d553f88c5614e407bb5',false)
  ) t(fn,prior,revised,standing) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc',encode(sha256(convert_to(prosrc,'UTF8')),'hex')
      INTO STRICT src,attrs,digest FROM pg_proc p
      WHERE p.oid=item.fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='s'
        AND p.proconfig=ARRAY['search_path=pg_catalog, public'];
    IF digest=item.revised THEN CONTINUE; END IF;
    IF digest<>item.prior THEN RAISE EXCEPTION 'unexpected queue reader predecessor: %',item.fn; END IF;
    src:=replace(src,'DECLARE','DECLARE q record;');
    IF item.standing THEN
      -- Replace the separate flash parking scan, not the historical totals.
      src:=split_part(src,'    eligible_packs :=',1)||$global$
    SELECT * INTO STRICT q FROM arena_ops.collection_queue_pending_v1(NULL,flash_parked);
    provider_hold_slots:=q.parked;
    IF selected_hint IS NOT NULL THEN
      SELECT count(*) INTO eligible_packs FROM jsonb_array_elements_text(selected_hint) h(pack)
       WHERE q.active_packs ? h.pack;
    END IF;
  ELSE
    SELECT NULL::bigint AS queued,NULL::bigint AS retired,NULL::bigint AS review,NULL::bigint AS unselected INTO q;
  END IF;

  SELECT count(*) FILTER (WHERE rb.unavailable_until$global$||split_part(src,'  SELECT count(*) FILTER (WHERE rb.unavailable_until',2);
      src:=replace(src,'    ''queued_slots'',CASE WHEN finite_selection THEN unissued_slots END,',projected);
      src:=replace(src,'WHERE j.job_id IS NULL)::bigint AS queued',
        'WHERE j.job_id IS NULL AND NOT (q.excluded ? (s.batch_id||'':''||s.slot)))::bigint AS queued');
      src:=replace(src,'WHERE j.job_id IS NULL AND
                 flash_parked','WHERE j.job_id IS NULL AND NOT (q.excluded ? (s.batch_id||'':''||s.slot)) AND
                 flash_parked');
      src:=replace(src,'          JOIN public.collection_batches b ON b.batch_id=s.batch_id',
                       '          LEFT JOIN public.collection_batches b ON b.batch_id=s.batch_id');
    ELSE
      src:=replace(src,'    ''queued_slots'',unissued_slots,',projected);
      src:=replace(src,'  WITH scope AS MATERIALIZED (
    SELECT CASE', '  SELECT * INTO STRICT q FROM arena_ops.collection_queue_pending_v1(validated_members,flash_parked);

  WITH scope AS MATERIALIZED (
    SELECT CASE');
      src:=replace(src,'WHERE j.job_id IS NULL)::bigint AS queued',
        'WHERE j.job_id IS NULL AND NOT (q.excluded ? (j.batch_id||'':''||j.slot)))::bigint AS queued');
      src:=replace(src,'WHERE j.job_id IS NULL AND
             flash_parked','WHERE j.job_id IS NULL AND NOT (q.excluded ? (j.batch_id||'':''||j.slot)) AND
             flash_parked');
    END IF;
    EXECUTE src;
    SELECT encode(sha256(convert_to(prosrc,'UTF8')),'hex') INTO STRICT digest
      FROM pg_proc p WHERE p.oid=item.fn AND to_jsonb(p)-'prosrc'=attrs;
    IF digest<>item.revised THEN RAISE EXCEPTION 'queue projection differs: %',digest; END IF;
  END LOOP;
END $patch$;
COMMIT;
