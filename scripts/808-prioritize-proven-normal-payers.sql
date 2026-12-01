-- A normal key with a confirmed, affordable provider balance sorts ahead of every
-- reserve and every unobserved key. Reuse the original locked payer SELECT for
-- that subset. If it is empty, run the complete selection in the same statement.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '4s';
SET LOCAL statement_timeout = '30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71', 0));
DO $upgrade$
DECLARE
 f regprocedure := 'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attributes jsonb; original text; query_text text; preferred text; fallback text;
 start_marker text := $start$SELECT r.registration_id,r.miner_hotkey,o.key_id openrouter_key_id INTO enrollment
   FROM public.collection_registrations r JOIN public.collection_keys o ON o.registration_id=r.registration_id
   CROSS JOIN LATERAL (SELECT public.collection_pool_available_v1(o.key_id,NULL) AS available OFFSET 0) capacity$start$;
 end_marker text := 'LIMIT 1 FOR UPDATE OF r,o;';
 rooms_join text := 'LEFT JOIN public.collection_provider_rooms_v1() balance';
 where_marker text := 'WHERE r.mode=''live'' AND o.provider=''openrouter''';
 start_pos integer; end_pos integer; schema_acl aclitem[]; had_create boolean;
BEGIN
 SELECT pg_get_functiondef(f), to_jsonb(p)-'prosrc' INTO STRICT body, attributes FROM pg_proc p
 WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF strpos(body,'standing_preferred_payer AS MATERIALIZED') > 0 THEN RETURN; END IF;
 start_pos:=strpos(body,start_marker);
 end_pos:=strpos(substr(body,start_pos),end_marker);
 IF start_pos=0 OR end_pos=0 OR cardinality(string_to_array(body,start_marker))<>2 THEN
   RAISE EXCEPTION 'unexpected standing payer selection';
 END IF;
 original:=substr(body,start_pos,end_pos-1+length(end_marker));
 IF cardinality(string_to_array(original,rooms_join))<>2 OR cardinality(string_to_array(original,where_marker))<>2
    OR strpos(original,'CASE WHEN balance.provider_room IS NULL THEN 0 ELSE least(capacity.available,balance.provider_room) END DESC,r.created_at,r.registration_id')=0
    OR strpos(original,'capacity.available>=spending')=0 OR strpos(original,'spare_keys')=0 OR strpos(original,'bill_rooms')=0 THEN
   RAISE EXCEPTION 'unexpected standing funding order or eligibility checks';
 END IF;
 query_text:=replace(rtrim(original,';'),' INTO enrollment','');
 preferred:=replace(replace(query_text,rooms_join,'JOIN standing_provider_rooms balance'),where_marker,
   $predicate$WHERE (r.consent#>>'{body,priority}')::integer=1
    AND o.key_id=ANY(ARRAY(SELECT cr.key_id FROM standing_provider_rooms cr WHERE cr.provider_room>=spending))
    AND r.mode='live' AND o.provider='openrouter'$predicate$);
 fallback:=replace(replace(query_text,rooms_join,'LEFT JOIN standing_provider_rooms balance'),where_marker,
   'WHERE NOT EXISTS(SELECT FROM standing_preferred_payer) AND r.mode=''live'' AND o.provider=''openrouter''');
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO schema_acl,had_create
 FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE replace(body, original,
   'WITH standing_provider_rooms AS MATERIALIZED (SELECT * FROM public.collection_provider_rooms_v1()),
    standing_preferred_payer AS MATERIALIZED ('||preferred||')
    SELECT picked.* INTO enrollment FROM (
      SELECT * FROM standing_preferred_payer UNION ALL SELECT * FROM ('||fallback||') remaining_payers
    ) picked;');
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=f) IS DISTINCT FROM attributes
    OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM schema_acl THEN
   RAISE EXCEPTION 'standing payer function authority changed';
 END IF;
END $upgrade$;
COMMIT;
