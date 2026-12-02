-- Model-only previews inspect the same slot and payer rules. Registered synthetic
-- batches with no due leases can share the two control locks with other previews.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $patch$
DECLARE
 fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 definition text; attributes jsonb; saved_acl aclitem[]; had_create boolean;
 locks text:=$before$ PERFORM pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));$before$;
 registered text:=' INSERT INTO public.collection_batches(';
 checked text:=' SELECT * INTO STRICT b FROM public.collection_batches WHERE batch_id=p_batch;';
 expire text:='PERFORM public.collection_expire_worker_leases_v1(false,p_epoch);';
BEGIN
 SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc' INTO STRICT definition,attributes FROM pg_proc p
 WHERE oid=fn AND proowner='lab_arena_owner'::regrole AND prosecdef AND provolatile='v';
 IF strpos(definition,'shared_model_preview boolean;')>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(definition,locks))<>2 OR cardinality(string_to_array(definition,registered))<>2
 OR cardinality(string_to_array(definition,checked))<>2 OR cardinality(string_to_array(definition,expire))<>2
 OR cardinality(string_to_array(definition,' first_rank_only boolean;'))<>2
 OR strpos(definition,'IF p_expected_model IS NULL THEN RETURN jsonb_build_object(''model'',generator); END IF;')=0
 THEN RAISE EXCEPTION 'unexpected model preview or financial admission'; END IF;
 definition:=replace(definition,' first_rank_only boolean;',' first_rank_only boolean; shared_model_preview boolean;');
 definition:=replace(definition,locks,$eligibility$ shared_model_preview:=pooled AND p_mode='live' AND p_expected_model IS NULL
   AND p_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
   AND EXISTS(SELECT FROM public.collection_batches b0 WHERE b0.batch_id=p_batch)
   AND EXISTS(SELECT FROM pg_proc x WHERE x.oid='public.collection_expire_worker_leases_v1(boolean,bigint)'::regprocedure
        AND encode(sha256(convert_to(x.prosrc,'UTF8')),'hex')='15b2163a0a587befdd75117144c9b3a13d826b279faa6471810b706fe0f8dad4')
   AND NOT EXISTS(SELECT FROM public.collection_jobs j WHERE j.status='running' AND j.lease_expires_at<=clock_timestamp())
   AND NOT EXISTS(SELECT FROM public.collection_governed_jobs g JOIN public.collection_jobs j USING(job_id)
        WHERE g.finished_epoch IS NULL AND g.startup_expires_at<=clock_timestamp() AND j.status='running'
          AND NOT EXISTS(SELECT FROM public.collection_calls c WHERE c.job_id=j.job_id));
 IF shared_model_preview THEN
   PERFORM pg_advisory_xact_lock_shared(hashtextextended('lab-arena-claim-control',0));
   PERFORM pg_advisory_xact_lock_shared(hashtextextended('collection_claim:finney:71',0));
 ELSE
$eligibility$||locks||'
 END IF;');
 -- Registration and expiry are writers. Keep them on the original exclusive
 -- path. Every model-bound claim still performs both, including after a preview.
 definition:=replace(definition,registered,' IF shared_model_preview IS NOT TRUE THEN'||registered);
 definition:=replace(definition,checked,' END IF;'||checked);
 definition:=replace(definition,expire,'IF shared_model_preview IS NOT TRUE THEN '||expire||' END IF;');
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO saved_acl,had_create FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE definition;
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=fn) IS DISTINCT FROM attributes
 OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM saved_acl THEN
   RAISE EXCEPTION 'standing preview privileges changed';
 END IF;
END
$patch$;
COMMIT;
