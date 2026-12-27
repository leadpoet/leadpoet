-- A newer small balance must not hide another eligible backup. Read each
-- account's last observation once, using the same tie-break as the credit ledger.
-- This changes the private diagnostic only. No payer, claim or balance changes.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';

DO $patch$
DECLARE
 f constant regprocedure := 'public.collection_funding_concentration_v1()'::regprocedure;
 prior constant text := $old$SELECT p.observed_at,p.account_room FROM public.collection_provider_credit p
 JOIN backups b ON b.account=p.account ORDER BY p.observed_at DESC,p.key_id LIMIT 1$old$;
 revised constant text := $new$SELECT p.observed_at,p.account_room FROM backups b
 CROSS JOIN LATERAL (
   SELECT c.observed_at,c.account_room,c.key_id FROM public.collection_provider_credit c
   WHERE c.account=b.account ORDER BY c.observed_at DESC,c.key_id LIMIT 1
 ) p
 -- Match FUNDING_BACKUP_MINUTES and the whole-minute age returned below.
 -- Choose the largest current reading, or the newest one if all are stale.
 ORDER BY CASE WHEN floor(extract(epoch FROM statement_timestamp()-p.observed_at)/60)<=1440
               THEN p.account_room END DESC NULLS LAST,
          p.observed_at DESC,p.key_id LIMIT 1$new$;
 body text; attrs jsonb; schema_acl aclitem[]; had_create boolean;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef
   AND p.provolatile='s' AND p.proconfig=ARRAY['search_path=pg_catalog'];
 IF strpos(body,'SELECT DISTINCT g.account FROM grants g')=0
    OR strpos(body,'floor(extract(epoch FROM statement_timestamp()-observed_at)/60)')=0
 THEN RAISE EXCEPTION 'unexpected backup aggregate'; END IF;
 IF cardinality(string_to_array(body,revised))=2 AND strpos(body,prior)=0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,prior))<>2 OR strpos(body,revised)>0
 THEN RAISE EXCEPTION 'unexpected funding report'; END IF;
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE')
 INTO STRICT schema_acl,had_create FROM pg_namespace WHERE nspname='public';
 IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
 EXECUTE replace(body,prior,revised);
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF pg_get_functiondef(f) IS DISTINCT FROM replace(body,prior,revised)
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM schema_acl
 THEN RAISE EXCEPTION 'funding report or authority changed unexpectedly'; END IF;
END $patch$;
COMMIT;
