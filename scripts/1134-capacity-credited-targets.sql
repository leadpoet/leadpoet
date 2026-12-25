-- The hourly monitor grouped paid failures with zero-price jobs. Count targets
-- once per finished job, before aggregation. Never estimate a pending charge.
-- No change to signed quotes, credit creation, selection, weights or payments.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';

DO $patch$
DECLARE
 f constant regprocedure := 'public.collection_capacity_v1()'::regprocedure;
 prior constant text := 'j.model,g.route,j.status,j.price_microusd,';
 revised constant text := $target$j.model,g.route,j.status,
        CASE WHEN j.status='accepted' THEN
          (SELECT coalesce(sum(p.price_microusd),0)
           FROM public.collection_job_payees_v1(j) p
           WHERE NOT EXISTS (SELECT FROM public.collection_forfeited_jobs x
                             WHERE x.job_id=j.job_id AND x.miner_hotkey=p.miner_hotkey)
             AND public.collection_reimbursement_payable_v1(j.accepted_epoch,p.miner_hotkey))
        WHEN j.status IN ('failed','rejected') THEN
          (SELECT coalesce(sum(c.reward_microusd),0)
           FROM public.collection_settled_usage_credits c
           WHERE c.job_id=j.job_id AND public.collection_reimbursement_payable_v1(c.source_epoch,c.miner_hotkey)
             AND NOT EXISTS (SELECT FROM public.collection_forfeited_jobs x
                             WHERE x.job_id=c.job_id AND x.miner_hotkey=c.miner_hotkey))
          + (SELECT coalesce(sum(r.reward_microusd),0)
             FROM public.collection_interrupted_reimbursements r
             WHERE r.job_id=j.job_id AND j.status='failed'
               AND public.collection_reimbursement_payable_v1(r.source_epoch,r.miner_hotkey))
        ELSE 0 END::bigint AS price_microusd,$target$;
 body text; attrs jsonb; schema_acl aclitem[]; had_create boolean;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef
   AND p.provolatile='s' AND p.proconfig=ARRAY['search_path=pg_catalog'];
 IF cardinality(string_to_array(body,revised))=2 AND strpos(body,prior)=0 THEN RETURN; END IF;
 IF cardinality(string_to_array(body,prior))<>2 OR strpos(body,revised)>0
    OR strpos(body,'coalesce(sum(j.price_microusd),0) AS rewarded_microusd')=0
 THEN RAISE EXCEPTION 'unexpected capacity report'; END IF;
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE')
 INTO STRICT schema_acl,had_create FROM pg_namespace WHERE nspname='public';
 IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
 EXECUTE replace(body,prior,revised);
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF pg_get_functiondef(f) IS DISTINCT FROM replace(body,prior,revised)
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM schema_acl
 THEN RAISE EXCEPTION 'capacity report or authority changed unexpectedly'; END IF;
END $patch$;
COMMIT;
