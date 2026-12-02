-- Administrative changes still take exclusive control. Within a stable pack a
-- model-only check may overlap one funded writer; two writers never overlap.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $patch$
DECLARE
 fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attrs jsonb; saved_acl aclitem[]; had_create boolean;
 declaration text:='shared_model_preview boolean;';
 eligibility text:='shared_model_preview:=pooled AND p_mode=''live'' AND p_expected_model IS NULL';
 shared_locks text:=$locks$ IF shared_model_preview THEN
   PERFORM pg_advisory_xact_lock_shared(hashtextextended('lab-arena-claim-control',0));
   PERFORM pg_advisory_xact_lock_shared(hashtextextended('collection_claim:finney:71',0));$locks$;
 writer text:='collection_standing_funded_writer:finney:71';
BEGIN
 SELECT pg_get_functiondef(fn),to_jsonb(f)-'prosrc' INTO STRICT body,attrs FROM pg_proc f
 WHERE f.oid=fn AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef AND f.provolatile='v';
 IF strpos(body,writer)>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,declaration))<>2 OR cardinality(string_to_array(body,eligibility))<>2
 OR cardinality(string_to_array(body,shared_locks))<>2
 OR strpos(body,'IF shared_model_preview IS NOT TRUE THEN PERFORM public.collection_expire_worker_leases_v1')=0
 OR strpos(body,'IF p_expected_model IS NULL THEN RETURN jsonb_build_object(''model'',generator); END IF;')=0
 THEN RAISE EXCEPTION 'unexpected standing model-preview or financial control contract'; END IF;
 body:=replace(body,declaration,declaration||' established_admission boolean;');
 body:=replace(body,eligibility,'established_admission:=pooled AND p_mode=''live'' AND p_expected_model IS DISTINCT FROM ''*''');
 body:=replace(body,shared_locks,$overlap$ shared_model_preview:=established_admission AND p_expected_model IS NULL;
 IF established_admission THEN
   PERFORM pg_advisory_xact_lock_shared(hashtextextended('lab-arena-claim-control',0));
   PERFORM pg_advisory_xact_lock_shared(hashtextextended('collection_claim:finney:71',0));
   IF NOT shared_model_preview THEN
     PERFORM pg_advisory_xact_lock(hashtextextended('collection_standing_funded_writer:finney:71',0));
   END IF;$overlap$);
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO saved_acl,had_create FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE body;
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT to_jsonb(f)-'prosrc' FROM pg_proc f WHERE oid=fn) IS DISTINCT FROM attrs
 OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM saved_acl THEN
   RAISE EXCEPTION 'standing admission authority changed';
 END IF;
END
$patch$;
COMMIT;
