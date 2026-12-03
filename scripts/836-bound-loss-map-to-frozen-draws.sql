-- The preliminary route map is compared only with this pack's frozen draw
-- budgets. The final serialized payer selection still reads authoritative room.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
 exact_fn regprocedure := 'public.collection_unpriced_route_funds_v1(jsonb)'::regprocedure;
 claim_fn regprocedure := 'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 bounded_fn regprocedure;
 exact_body text; claim_def text; claim_attrs jsonb;
 bounded_body text;
 original_room text := 'public.collection_clipped_signed_room_v1(g.key_id,g.provider_room)';
 bounded_room text := 'public.collection_clipped_signed_room_v1(g.key_id,least(g.provider_room,p_max_draw))';
 declaration text := 'shared_model_preview boolean;';
 original_call text := E'IF NOT research_pool THEN\n       bill_rooms:=public.collection_unpriced_route_funds_v1(p_routes);';
 bounded_call text := $call$frozen_draw_max:=CASE WHEN NOT research_pool THEN (
       SELECT max((p_budgets->>m.model)::bigint) FROM jsonb_array_elements_text(p_models) m(model)
     ) END;
     IF frozen_draw_max<10000000000 THEN
       bill_rooms:=public.collection_unpriced_route_funds_v1(p_routes,frozen_draw_max);
     ELSIF NOT research_pool THEN
       bill_rooms:=public.collection_unpriced_route_funds_v1(p_routes);
     END IF;
     IF NOT research_pool THEN$call$;
 source_guard text := $guard$BEGIN
 -- An update to the canonical route policy must take effect immediately.
 IF NOT EXISTS (SELECT FROM pg_proc f WHERE f.oid='public.collection_unpriced_route_funds_v1(jsonb)'::regprocedure
      AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef AND f.provolatile='s'
      AND encode(sha256(convert_to(f.prosrc,'UTF8')),'hex')='383cbcf819f7c657cfa847fd6e45ed69f0b021d208eeede505d9e601bf8b7d16')
 THEN RETURN public.collection_unpriced_route_funds_v1(routes); END IF;$guard$;
 prior_acl aclitem[]; had_create boolean;
BEGIN
 SELECT f.prosrc INTO STRICT exact_body
 FROM pg_proc f WHERE f.oid=exact_fn AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef AND f.provolatile='s';
 SELECT pg_get_functiondef(f.oid),to_jsonb(f)-'prosrc' INTO STRICT claim_def,claim_attrs
 FROM pg_proc f WHERE f.oid=claim_fn AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef AND f.provolatile='v';
 bounded_fn:=to_regprocedure('public.collection_unpriced_route_funds_v1(jsonb,bigint)');
 IF bounded_fn IS NULL THEN
   IF encode(sha256(convert_to(exact_body,'UTF8')),'hex')<>'383cbcf819f7c657cfa847fd6e45ed69f0b021d208eeede505d9e601bf8b7d16'
      OR cardinality(string_to_array(exact_body,original_room))<>2
      OR cardinality(string_to_array(claim_def,declaration))<>2
      OR cardinality(string_to_array(claim_def,original_call))<>2
   THEN RAISE EXCEPTION 'unexpected loss policy or preliminary funding read'; END IF;
   SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO prior_acl,had_create
   FROM pg_namespace WHERE nspname='public';
   GRANT CREATE ON SCHEMA public TO lab_arena_owner;
   bounded_body:=replace(replace(exact_body,original_room,bounded_room),'BEGIN',source_guard);
   EXECUTE format('CREATE FUNCTION public.collection_unpriced_route_funds_v1(routes jsonb,p_max_draw bigint)
     RETURNS jsonb LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS %L',bounded_body);
   ALTER FUNCTION public.collection_unpriced_route_funds_v1(jsonb,bigint) OWNER TO lab_arena_owner;
   REVOKE ALL ON FUNCTION public.collection_unpriced_route_funds_v1(jsonb,bigint)
     FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
   -- A pack at the full signed-budget ceiling still uses the exact lookup.
   -- Licensed research keeps its independent funding path from migration 835.
   EXECUTE replace(replace(claim_def,declaration,declaration||' frozen_draw_max bigint;'),original_call,bounded_call);
   IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
   IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
   THEN RAISE EXCEPTION 'schema authority changed'; END IF;
   bounded_fn:='public.collection_unpriced_route_funds_v1(jsonb,bigint)'::regprocedure;
 END IF;
 IF NOT EXISTS(SELECT FROM pg_proc f WHERE f.oid=bounded_fn AND f.proowner='lab_arena_owner'::regrole
        AND f.prosecdef AND f.provolatile='s' AND f.proconfig=ARRAY['search_path=pg_catalog']
        AND encode(sha256(convert_to(replace(replace(f.prosrc,bounded_room,original_room),source_guard,'BEGIN'),'UTF8')),'hex')
            ='383cbcf819f7c657cfa847fd6e45ed69f0b021d208eeede505d9e601bf8b7d16'
        AND cardinality(string_to_array(f.prosrc,bounded_room))=2
        AND NOT EXISTS(SELECT FROM aclexplode(coalesce(f.proacl,acldefault('f',f.proowner))) a WHERE a.grantee<>f.proowner))
    OR NOT EXISTS(SELECT FROM pg_proc f WHERE f.oid=claim_fn AND cardinality(string_to_array(f.prosrc,bounded_call))=2
                  AND to_jsonb(f)-'prosrc'=claim_attrs)
 THEN RAISE EXCEPTION 'unexpected bounded loss map, funding authority or claim'; END IF;
END
$migration$;
COMMIT;
