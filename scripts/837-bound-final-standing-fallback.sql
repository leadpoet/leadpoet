-- A provider-confirmed grant is ranked by its usable room. For an unobserved
-- grant the native fallback sorts by priority and enrollment order, and only
-- needs to prove its signed cap covers this draw. Both paths still lock r,o.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $patch$
DECLARE
 f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 original text; attributes jsonb; prior_acl aclitem[]; had_create boolean;
 full_read text:=$old$CROSS JOIN LATERAL (SELECT public.collection_pool_available_v1(o.key_id,NULL) AS available OFFSET 0) capacity
   LEFT JOIN standing_provider_rooms balance ON balance.key_id=o.key_id$old$;
 bounded_read text:=$new$LEFT JOIN standing_provider_rooms balance ON balance.key_id=o.key_id
   CROSS JOIN LATERAL (SELECT public.collection_clipped_signed_room_v1(o.key_id,coalesce(balance.provider_room,spending)) AS available OFFSET 0) capacity$new$;
 fallback_order text:=$rank$CASE WHEN balance.provider_room IS NULL THEN 0 ELSE least(capacity.available,balance.provider_room) END DESC,r.created_at,r.registration_id
   LIMIT 1 FOR UPDATE OF r,o) remaining_payers$rank$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT original,attributes
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='v';
 IF cardinality(string_to_array(original,fallback_order))<>2
    OR strpos(original,'capacity.available>=spending AND (balance.provider_room IS NULL OR balance.provider_room>=spending)')=0
    OR strpos(original,'WHERE NOT EXISTS(SELECT FROM standing_preferred_payer)')=0
 THEN RAISE EXCEPTION 'unrecognized standing fallback membership or ranking'; END IF;
 IF strpos(original,bounded_read)>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(original,full_read))<>2 THEN RAISE EXCEPTION 'unrecognized final fallback funding read'; END IF;
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO prior_acl,had_create FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE replace(original,full_read,bounded_read);
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attributes
    OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
 THEN RAISE EXCEPTION 'standing fallback authority changed'; END IF;
END
$patch$;
COMMIT;
