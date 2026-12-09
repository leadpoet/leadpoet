-- Read research key usage through the per-key call index.
--
-- collection_research_key_room_v1 (migration 822) joined every same-fingerprint
-- key to collection_calls and LEFT JOINed collection_call_receipts before its
-- OR filter. With about 1.9M calls and 1.9M receipts, PostgreSQL hashes both
-- whole tables for every key: 1.3-3.6 s per research key. A governed research
-- claim ranks the OpenRouter and Deepline payers and so evaluates four keys,
-- which pushes collection_governed_claim_v1 past the gateway's 8 s RPC read
-- deadline. Every first research claim then fails with ReadTimeout or
-- 55P03 and rolls back, so no licensed research job can be admitted.
--
-- Probe collection_calls by key through collection_calls_key_time and each
-- receipt by its primary key instead. Both lateral reads carry OFFSET 0 so the
-- planner cannot flatten them back into whole-table hash joins. The rows, the OR filter, the grouping
-- and the result are unchanged: a receipt is unique on (job_id, request_id),
-- so the lateral lookup returns the same zero or one row as the LEFT JOIN.
-- Only the function body changes; its signature, owner, SECURITY DEFINER,
-- volatility, search_path and grants are verified unchanged.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE research_key_room_acl_896 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $patch$
DECLARE
 room regprocedure:='public.collection_research_key_room_v1(uuid,uuid)'::regprocedure;
 original_room constant text:='c38009674ab524da32f1789aac2a24e32cf44634ab190fba86346c875c6b781b';
 updated_room text;
 current_room text;
 room_attrs jsonb;
 new_prosrc constant text:=$body$
 WITH key AS MATERIALIZED (
  SELECT k.* FROM public.collection_keys k JOIN public.collection_registrations r USING(registration_id)
  WHERE k.key_id=p_key AND r.mode='live' AND k.miner_hotkey=r.miner_hotkey
   AND r.consent#>>'{body,task_scope}'='live_gtm_research'
   AND r.consent#>>'{body,funded_provider}'=k.provider
 ), same_key AS MATERIALIZED (
  SELECT old.key_id FROM key k JOIN public.collection_keys old
   ON old.fingerprint=k.fingerprint AND old.provider=k.provider
 ), usage AS (
  SELECT c.job_id,sum(coalesce(rc.cost_microusd,c.reserved_microusd)) accounted
  FROM same_key old
  CROSS JOIN LATERAL (SELECT c.job_id,c.request_id,c.key_id,c.reserved_microusd
                      FROM public.collection_calls c WHERE c.key_id=old.key_id OFFSET 0) c
  LEFT JOIN LATERAL (SELECT rc.cost_microusd FROM public.collection_call_receipts rc
                     WHERE rc.job_id=c.job_id AND rc.request_id=c.request_id OFFSET 0) rc ON true
  WHERE c.key_id=p_key OR rc.cost_microusd IS NULL GROUP BY c.job_id
 ), running AS (
  SELECT j.job_id,j.budget_microusd FROM public.collection_jobs j,key k
  WHERE (j.openrouter_key_id=p_key OR j.deepline_key_id=p_key) AND j.status='running'
    AND j.lease_expires_at>statement_timestamp() AND j.job_id IS DISTINCT FROM p_job
 )
 SELECT greatest(0,k.daily_cap_microusd-(SELECT coalesce(sum(greatest(coalesce(u.accounted,0),coalesce(r.budget_microusd,0))),0)
  FROM usage u FULL JOIN running r USING(job_id)))::bigint FROM key k;
$body$;
BEGIN
 updated_room:=encode(sha256(convert_to(new_prosrc,'UTF8')),'hex');
 SELECT encode(sha256(convert_to(p.prosrc,'UTF8')),'hex'),to_jsonb(p)-'prosrc'
 INTO STRICT current_room,room_attrs
 FROM pg_proc p WHERE p.oid=room AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='s';

 IF current_room NOT IN (original_room,updated_room) THEN
   RAISE EXCEPTION 'unexpected collection_research_key_room_v1 predecessor %',current_room;
 END IF;

 IF current_room=original_room THEN
   EXECUTE format(
     'CREATE OR REPLACE FUNCTION public.collection_research_key_room_v1(p_key uuid,p_job uuid) RETURNS bigint LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS %L',
     new_prosrc
   );
 END IF;

 IF (SELECT encode(sha256(convert_to(p.prosrc,'UTF8')),'hex') FROM pg_proc p WHERE p.oid=room)<>updated_room
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=room) IS DISTINCT FROM room_attrs THEN
   RAISE EXCEPTION 'collection_research_key_room_v1 authority or body differs';
 END IF;

 IF NOT (SELECT had_create FROM research_key_room_acl_896) THEN
   REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM research_key_room_acl_896) THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $patch$;

COMMIT;
