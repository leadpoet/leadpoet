-- A provider budget denial limits future dispatch. The original bill stays authoritative.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE refusal_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE INDEX IF NOT EXISTS collection_recent_budget_refusals ON public.collection_jobs(finished_at, openrouter_key_id)
 WHERE status='failed' AND mode='live' AND quality ? 'funding_refusal' AND batch_id LIKE 'pool-%';

-- The billing account can contain independently budgeted workspaces. Only the
-- exact denied credential is proved unusable. Preserve already leased jobs.
DO $patch$
DECLARE rooms regprocedure:='public.collection_provider_rooms_v1()'::regprocedure;
 room_src text; def text; room_meta jsonb;
BEGIN
 SELECT prosrc,pg_get_functiondef(rooms),to_jsonb(f)-'prosrc' INTO STRICT room_src,def,room_meta FROM pg_proc f
 WHERE oid=rooms AND proowner='lab_arena_owner'::regrole AND prosecdef AND provolatile='s';
 IF strpos(room_src,'WITH funding_refusals AS MATERIALIZED')=0 THEN
   IF encode(sha256(convert_to(room_src,'UTF8')),'hex')<>'17d15e3635201bb411deacb71b872099158bd6598b71954c1b37a1eb92e3d76c'
   THEN RAISE EXCEPTION 'unexpected provider balance contract'; END IF;
   -- A recently denied key without a fresh balance must also be unavailable to
   -- the fallback selector. Other keys retain their original NULL/observed semantics.
   EXECUTE replace(def,room_src,replace($query$
 SELECT coalesce(observed.key_id,denied.key_id),
        CASE WHEN denied.key_id IS NOT NULL THEN 0::bigint ELSE observed.provider_room END
 FROM (__ORIGINAL_BALANCE_QUERY__) observed(key_id,provider_room)
 FULL JOIN (
 WITH funding_refusals AS MATERIALIZED (
  SELECT DISTINCT original.fingerprint
  FROM public.collection_jobs j JOIN public.collection_keys original ON original.key_id=j.openrouter_key_id AND original.provider='openrouter'
  JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id=original.key_id AND c.provider='openrouter'
         AND c.request_id=j.quality#>>'{funding_refusal,request_id}'
  JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
         AND r.http_status=403 AND r.response_hash=j.quality#>>'{funding_refusal,response_hash}'
  JOIN public.collection_governed_jobs refused_draw ON refused_draw.job_id=j.job_id
  WHERE j.mode='live' AND j.status='failed' AND j.batch_id LIKE 'pool-%' AND j.quality ? 'funding_refusal'
    AND j.deepline_key_id IS NULL AND j.quality#>>'{funding_refusal,limit_source}' IN
      ('openrouter_key_limit','openrouter_guardrail_budget','openrouter_workspace_budget')
    AND j.finished_at>statement_timestamp()-interval '5 minutes'
    AND c.created_at>statement_timestamp()-interval '5 minutes'
    AND NOT EXISTS (
      SELECT FROM public.collection_calls paid
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
      JOIN public.collection_jobs done USING(job_id)
      JOIN public.collection_governed_jobs served USING(job_id)
      WHERE paid.key_id=original.key_id AND paid.provider='openrouter' AND paid.created_at>j.finished_at
       AND done.status='accepted' AND done.price_microusd>0 AND bill.http_status=200 AND bill.cost_microusd>0
       AND bill.provider_id IS NOT NULL AND (served.model,served.route)=(refused_draw.model,refused_draw.route)
    )
 )
 SELECT DISTINCT k.key_id FROM funding_refusals d JOIN public.collection_keys k ON k.provider='openrouter' AND k.revoked_at IS NULL
 JOIN public.collection_registrations g ON g.registration_id=k.registration_id AND g.mode='live'
    AND g.revoked_at IS NULL AND g.consent#>>'{body,task_scope}'='sales_sandbox'
 WHERE k.fingerprint=d.fingerprint
 ) denied USING(key_id)
$query$,'__ORIGINAL_BALANCE_QUERY__',room_src));
 END IF;
 IF (SELECT to_jsonb(f)-'prosrc' FROM pg_proc f WHERE oid=rooms) IS DISTINCT FROM room_meta
 THEN RAISE EXCEPTION 'funding function privileges changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.refusal_schema_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.refusal_schema_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
