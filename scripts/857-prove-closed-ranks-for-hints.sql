-- A standing hint can sometimes prove every lower rank closed with a single
-- original draw and fresh key ceilings. The financial allocator remains authoritative.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE schema_acl_857 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE OR REPLACE FUNCTION public.collection_hint_lower_ranks_closed_v1()
RETURNS boolean LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $closed$
 WITH bound AS MATERIALIZED (
   -- The canonical floor is a minimum. One established, still-unfinished
   -- rank-zero draw therefore bounds the floor of every lower rank from above.
   SELECT s.draw_cap AS ceiling
   FROM public.collection_selected_slots s JOIN public.collection_batches b USING(batch_id)
   WHERE s.work_rank=0 AND s.draw_cap>0 AND s.draw_cap=(b.budgets->>(b.models->>s.slot))::bigint
     AND b.models->>s.slot IS DISTINCT FROM (SELECT public.collection_unavailable_flash_v1())
     AND NOT EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)
                     AND j.status IN ('accepted','rejected','failed'))
     AND EXISTS(SELECT FROM public.collection_jobs j WHERE j.batch_id=s.batch_id AND j.model=b.models->>s.slot
                AND j.mode='live' AND j.status='accepted' AND j.artifact_sha256 IS NOT NULL AND j.price_microusd>0)
   ORDER BY s.draw_cap,s.batch_id,s.slot LIMIT 1
 ), fresh AS MATERIALIZED (
   SELECT z.key_id,z.provider_room,b.ceiling
   FROM bound b CROSS JOIN public.collection_provider_rooms_v1() z
   JOIN public.collection_keys k USING(key_id) JOIN public.collection_registrations r USING(registration_id)
   WHERE z.provider_room>0 AND r.mode='live' AND k.provider='openrouter'
     AND k.miner_hotkey=r.miner_hotkey AND r.revoked_at IS NULL AND k.revoked_at IS NULL
     AND r.consent#>>'{body,task_scope}'='sales_sandbox'
 )
 SELECT CASE WHEN (SELECT count(*)=5 FROM pg_proc p JOIN (VALUES
   ('public.collection_phase_grant_map_v1(text)'::regprocedure,'0247625d645f285a0abad745e21abaae0177a1adaf55da101fc0660b95c8d9ff'),
   ('public.collection_spare_grants_v1(bigint)'::regprocedure,'57db542009bf6e74a3d258097e514a22c8fbdeb594efa132166be97bc7c3a2bd'),
   ('public.collection_pool_available_v1(uuid,uuid)'::regprocedure,'48c6115840127a93477780548cbbd48d7f025c1abf8c7d40b6d198708ef912d3'),
   ('public.collection_clipped_signed_room_v1(uuid,bigint)'::regprocedure,'8a18257811fbc1701ab950a75e990e17cb8b540d482e08131a6e4a33a35a8780'),
   ('public.collection_clipped_signed_room_v1(uuid,bigint,uuid)'::regprocedure,'5fff956fac774004f373452653c5a473bbb844ce4da15cac65c5ade38505e466')
 ) pin(id,digest) ON p.oid=pin.id WHERE encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=pin.digest)
 THEN EXISTS(SELECT FROM fresh) AND NOT EXISTS(
   -- Any eligible spare must have strictly less room than the floor before holds.
   -- A candidate with both remaining ceilings >= the bound cannot be a spare.
   -- A small or uncertain candidate delegates the entire decision to the native map.
   SELECT FROM fresh f WHERE f.provider_room<f.ceiling OR
       coalesce(public.collection_clipped_signed_room_v1(f.key_id,f.ceiling),0)<f.ceiling
 ) ELSE false END
$closed$;
ALTER FUNCTION public.collection_hint_lower_ranks_closed_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_hint_lower_ranks_closed_v1()
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
DO $patch$
DECLARE
 f regprocedure:='public.collection_hint_slots_v1()'::regprocedure;
 definition text;body text;attrs jsonb;
 old text:='public.collection_phase_grant_map_v1(NULL) rooms';
 updated text:='CASE WHEN public.collection_hint_lower_ranks_closed_v1()
             THEN ''{"1":{"maximum":0},"2":{"maximum":0},"3":{"maximum":0}}''::jsonb
             ELSE public.collection_phase_grant_map_v1(NULL) END rooms';
BEGIN
 SELECT pg_get_functiondef(f),p.prosrc,to_jsonb(p)-'prosrc' INTO STRICT definition,body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND NOT p.prosecdef;
 IF position(updated IN body)=0 THEN
   IF encode(sha256(convert_to(body,'UTF8')),'hex')<>'a28b049f915300b445df5dd89e33ea8ee9de5c186c4a9c6e2e80d487a0163704'
      OR cardinality(string_to_array(body,old))<>2 THEN RAISE EXCEPTION 'unexpected standing hint projection'; END IF;
   EXECUTE replace(definition,old,updated);
 END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'standing hint access changed'; END IF;
 IF NOT (SELECT had_create FROM schema_acl_857) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM schema_acl_857)
 THEN RAISE EXCEPTION 'public schema privileges changed'; END IF;
END $patch$;
COMMIT;
