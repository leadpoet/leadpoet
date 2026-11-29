-- Optional ranks on existing frozen draws. A spare grant can buy lower work
-- only when its protected funding account cannot cover a higher draw.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE phase_prior_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;
ALTER TABLE public.collection_selected_slots
 ADD COLUMN work_rank smallint NOT NULL DEFAULT 0 CHECK(work_rank BETWEEN 0 AND 3),
 ADD COLUMN draw_cap bigint CHECK(draw_cap BETWEEN 1 AND 10000000000),
 ADD CHECK (work_rank=0 OR draw_cap IS NOT NULL);
CREATE INDEX collection_selected_rank_cap ON public.collection_selected_slots(work_rank,draw_cap,batch_id,slot);

CREATE FUNCTION public.collection_spare_grants_v1(protect bigint) RETURNS jsonb
 LANGUAGE sql STABLE STRICT SECURITY DEFINER SET search_path=pg_catalog AS $rooms$
 WITH fresh_rooms AS MATERIALIZED (
   SELECT * FROM public.collection_provider_rooms_v1() WHERE provider_room>0
 ), funded_accounts AS MATERIALIZED (
   SELECT DISTINCT proof.account FROM fresh_rooms z JOIN public.collection_provider_credit proof USING(key_id)
 ), wallet_credit AS MATERIALIZED (
   -- Conservative lower bound on genuinely unencumbered common funding.
   -- Subtract all account debits since its oldest current proof, using the
   -- existing accounting routine. Key-specific ceilings are checked separately.
   SELECT h.account, greatest(0,
     min(least(h.account_room,h.shared_room)) FILTER (WHERE h.observed_at>statement_timestamp()-interval '15 minutes')
       - public.collection_credit_debits_v1(array_agg(h.key_id),
         min(h.observed_at) FILTER (WHERE h.observed_at>statement_timestamp()-interval '15 minutes'))) free_pool
   FROM public.collection_provider_credit h JOIN funded_accounts f USING(account) GROUP BY h.account
 ), active_holds AS MATERIALIZED (
   SELECT openrouter_key_id key_id, sum(budget_microusd) held FROM public.collection_jobs
   WHERE mode='live' AND status='running' AND lease_expires_at>statement_timestamp() GROUP BY openrouter_key_id
 ), grants AS MATERIALIZED (
   SELECT k.key_id,r.consent#>>'{body,priority}' priority,proof.account,room.provider_room,
     public.collection_pool_available_v1(k.key_id,NULL) signed_room,coalesce(h.held,0) held
   FROM public.collection_keys k JOIN public.collection_registrations r USING(registration_id)
   JOIN public.collection_provider_credit proof ON proof.key_id=k.key_id
   JOIN funded_accounts wallet ON wallet.account=proof.account
   LEFT JOIN fresh_rooms room ON room.key_id=k.key_id
   LEFT JOIN active_holds h ON h.key_id=k.key_id
   WHERE r.mode='live' AND k.provider='openrouter' AND k.miner_hotkey=r.miner_hotkey
     AND r.revoked_at IS NULL AND k.revoked_at IS NULL AND r.consent#>>'{body,task_scope}'='sales_sandbox'
 ), wallet_holds AS (
   SELECT g.*,sum(g.held) OVER (PARTITION BY g.account) account_held
   FROM grants g WHERE g.account IS NOT NULL
 ), potentials AS (
   SELECT h.*,least(h.signed_room+h.held,h.provider_room+h.account_held) upper_room FROM wallet_holds h
 ), wallets AS (
   SELECT g.*, coalesce(sum(g.upper_room) FILTER(WHERE g.upper_room>=protect)
                          OVER (PARTITION BY g.account),0) protected_pool
   FROM potentials g
 ), usable AS (
   SELECT w.key_id,w.priority,least(w.signed_room,w.provider_room,greatest(0,v.free_pool-w.protected_pool)) available
   FROM wallets w JOIN wallet_credit v USING(account)
   WHERE w.upper_room<protect AND w.provider_room>0 AND w.signed_room>0
   AND NOT EXISTS (SELECT FROM public.collection_calls c JOIN public.collection_call_receipts b USING(job_id,request_id)
       WHERE c.key_id=w.key_id AND b.http_status IN(401,402) AND c.created_at>statement_timestamp()-interval '1 hour')
 )
 SELECT jsonb_build_object('maximum',coalesce(max(available),0),'normal',coalesce(max(available) FILTER(WHERE priority='1'),0),
   'keys',coalesce(jsonb_object_agg(key_id,available),'{}'::jsonb)) FROM usable
$rooms$;
ALTER FUNCTION public.collection_spare_grants_v1(bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_spare_grants_v1(bigint) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE FUNCTION public.collection_phase_grant_map_v1(p_batch text) RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $map$
SELECT jsonb_object_agg(l.work_rank::text,public.collection_spare_grants_v1(l.floor))
     FROM (
       SELECT ranks.work_rank,(
         SELECT min(CASE WHEN h.draw_cap IS NULL THEN 1
                         WHEN frozen_pack.batch_id IS NOT NULL AND (frozen_pack.budgets->>(frozen_pack.models->>h.slot))::bigint IS DISTINCT FROM h.draw_cap THEN 1
                         ELSE h.draw_cap END)
         FROM public.collection_selected_slots h LEFT JOIN public.collection_batches frozen_pack ON frozen_pack.batch_id=h.batch_id
         WHERE h.work_rank<ranks.work_rank AND NOT EXISTS (
           SELECT FROM public.collection_jobs j WHERE j.batch_id=h.batch_id AND j.slot=h.slot
             AND j.status IN ('accepted','rejected','failed'))
       ) AS floor
       FROM (SELECT DISTINCT s.work_rank FROM public.collection_selected_slots s
             WHERE (p_batch IS NULL OR s.batch_id=p_batch) AND s.work_rank>0) ranks
     ) l WHERE l.floor IS NOT NULL;
$map$;
ALTER FUNCTION public.collection_phase_grant_map_v1(text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_phase_grant_map_v1(text) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- The existing pack hint prevents every idle worker from scanning lower packs
-- that cannot consume any independently fundable draw. The claim repeats the
-- same check under its lock. This hint never creates jobs or reserves spend.
CREATE OR REPLACE FUNCTION public.collection_selected_packs_v1() RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $hint$
 WITH caps AS MATERIALIZED (SELECT public.collection_phase_grant_map_v1(NULL) AS rooms)
 SELECT CASE WHEN EXISTS (SELECT FROM public.collection_selected_slots)
 THEN coalesce((
   SELECT jsonb_agg(DISTINCT s.batch_id ORDER BY s.batch_id)
   FROM public.collection_selected_slots s CROSS JOIN caps
   WHERE NOT EXISTS (SELECT FROM public.collection_jobs j WHERE j.batch_id=s.batch_id AND j.slot=s.slot)
   AND (caps.rooms->s.work_rank::text IS NULL OR s.draw_cap<=(caps.rooms->s.work_rank::text->>'maximum')::bigint)
 ),'[]'::jsonb) END
$hint$;

DO $phase$
DECLARE f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attrs jsonb; marker text;
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE p.oid=f AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 marker:='normal_funds bigint;';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected allocation declarations'; END IF;
 body:=replace(body,marker,marker||' phase_rooms jsonb; spare_keys jsonb;');
 marker:='     WITH held_routes AS MATERIALIZED (';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected route admission'; END IF;
 body:=replace(body,marker,$compute$
     SELECT public.collection_phase_grant_map_v1(p_batch) INTO phase_rooms;
$compute$||marker);
 marker:='FROM generate_series(0,jsonb_array_length(p_models)-1) AS candidate(slot)';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected candidate slots'; END IF;
 body:=replace(body,marker,marker||$join$
     LEFT JOIN public.collection_selected_slots selection ON selection.batch_id=p_batch AND selection.slot=candidate.slot$join$);
 marker:='      AND NOT EXISTS(SELECT FROM public.collection_jobs claimed WHERE claimed.batch_id=p_batch AND claimed.slot=candidate.slot)';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected issued slot exclusion'; END IF;
 body:=replace(body,marker,marker||$grant$
      AND (selection.draw_cap IS NULL OR selection.draw_cap=(p_budgets->>(p_models->>candidate.slot))::bigint)
      AND (p_budgets->>(p_models->>candidate.slot))::bigint<=coalesce((phase_rooms->selection.work_rank::text->>'maximum')::bigint,available)$grant$);
 marker:='ORDER BY ((p_budgets->>(p_models->>candidate.slot))::bigint<=normal_funds) DESC,';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected normal-priority ordering'; END IF;
 body:=replace(body,marker,'ORDER BY coalesce(selection.work_rank,0), ((p_budgets->>(p_models->>candidate.slot))::bigint<=coalesce((phase_rooms->selection.work_rank::text->>''normal'')::bigint,normal_funds)) DESC,');
 marker:='   IF NOT FOUND THEN RETURN NULL; END IF;'||E'\n   ELSE\n';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected final standing slot'; END IF;
 body:=replace(body,marker,'   IF NOT FOUND THEN RETURN NULL; END IF;'||$pick$
   IF phase_rooms IS NOT NULL THEN
     SELECT phase_rooms->s.work_rank::text->'keys' INTO spare_keys FROM public.collection_selected_slots s WHERE s.batch_id=p_batch AND s.slot=n;
   END IF;
   ELSE
$pick$);
 marker:='AND capacity.available>=spending AND (balance.provider_room IS NULL OR balance.provider_room>=spending)';
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected grant funding check'; END IF;
 body:=replace(body,marker,marker||' AND (spare_keys IS NULL OR coalesce((spare_keys->>o.key_id::text)::bigint,0)>=spending)');
 EXECUTE body;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN RAISE EXCEPTION 'allocator permissions changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.phase_prior_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.phase_prior_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $phase$;
COMMIT;
