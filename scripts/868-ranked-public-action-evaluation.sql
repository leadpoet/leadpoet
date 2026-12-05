-- Register the new response policy on the same frozen inputs. Registration
-- creates neither selected slots nor jobs. Original jobs and bills keep their IDs.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $register$
DECLARE
 original constant text:='pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa';
 revised constant text:='pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd';
 old_literal text:=quote_literal(original); roster_literals text:=old_literal||','||quote_literal(revised);
 grant_check regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 bill regprocedure:='public.collection_verified_generator_bill_v1(uuid)'::regprocedure;
 reward regprocedure:='public.collection_reward_job_guard_v1()'::regprocedure;
 release_fn regprocedure:='public.collection_evaluation_release_v1(text)'::regprocedure;
 held_fn regprocedure:='public.collection_held_evaluation_draws_v1()'::regprocedure;
 original_roster public.collection_evaluation_rosters; new_roster public.collection_evaluation_rosters;
 original_batch public.collection_batches; new_batch public.collection_batches;
 fn regprocedure; marker text; replacement text; body text; attrs jsonb;
BEGIN
 SELECT * INTO STRICT original_roster FROM public.collection_evaluation_rosters WHERE batch_id=original;
 SELECT * INTO STRICT original_batch FROM public.collection_batches WHERE batch_id=original;
 INSERT INTO public.collection_evaluation_rosters
   (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES (revised,original_roster.namespace,original_roster.purpose,original_roster.route_map,
         original_roster.slot_caps,original_roster.canary_slots,original_roster.max_unique_requests)
 ON CONFLICT (batch_id) DO NOTHING;
 SELECT * INTO STRICT new_roster FROM public.collection_evaluation_rosters WHERE batch_id=revised;
 IF (to_jsonb(original_roster)-'batch_id'-'created_at') IS DISTINCT FROM
    (to_jsonb(new_roster)-'batch_id'-'created_at') THEN RAISE EXCEPTION 'ranked roster mismatch'; END IF;
 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES (revised,original_batch.mode,original_batch.harness_commit,original_batch.scenario_ids,
         original_batch.models,original_batch.prices,original_batch.budgets,original_batch.experiment_terms_hash)
 ON CONFLICT (batch_id) DO NOTHING;
 SELECT * INTO STRICT new_batch FROM public.collection_batches WHERE batch_id=revised;
 IF (new_batch.mode,new_batch.harness_commit,new_batch.scenario_ids,new_batch.models,new_batch.prices,
     new_batch.budgets,new_batch.experiment_terms_hash) IS DISTINCT FROM
    (original_batch.mode,original_batch.harness_commit,original_batch.scenario_ids,original_batch.models,
     original_batch.prices,original_batch.budgets,original_batch.experiment_terms_hash)
 THEN RAISE EXCEPTION 'ranked batch mismatch'; END IF;

 -- Extend only the exact historical allowlists. The underlying lease, payout,
 -- release-wave and canary predicates still run with the job's own batch ID.
 FOR fn,marker,replacement IN SELECT * FROM (VALUES
   (grant_check,'ranked_wave boolean := p_batch='||old_literal,'ranked_wave boolean := p_batch IN ('||roster_literals||')'),
   (bill,','||old_literal||')',','||roster_literals||')'),
   (reward,','||old_literal||')',','||roster_literals||')'),
   (reward,'WHEN NEW.batch_id='||old_literal||' THEN','WHEN NEW.batch_id IN ('||roster_literals||') THEN'),
   (release_fn,old_literal||')',roster_literals||')'),
   (release_fn,'ranked_canary_pending:=p_batch='||old_literal,'ranked_canary_pending:=p_batch IN ('||roster_literals||')'),
   (held_fn,old_literal||')',roster_literals||')')
 ) changes LOOP
   SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
     FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
   -- Some predicates use the same list on multiple lines. Match only the
   -- original form on a first install; later runs recognize the installed form.
   IF strpos(body,replacement)>0 AND strpos(body,marker)=0 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(body,marker))<>2 THEN
     RAISE EXCEPTION 'unexpected predecessor in % near %',fn,marker;
   END IF;
   EXECUTE replace(body,marker,replacement);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'function authority changed in %',fn; END IF;
 END LOOP;
 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(body,revised)=0 THEN
   marker:='batch_id = '||old_literal||'::text';
   IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected ranked job check'; END IF;
   body:=replace(body,marker,'batch_id IN ('||roster_literals||')');
   ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
   EXECUTE 'ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ('||body||') NOT VALID';
 END IF;
END $register$;

-- The measured request carries a job and lease. Resolve its immutable batch
-- inside the same statement; v1 still verifies the lease, case, wire and bill.
CREATE OR REPLACE FUNCTION public.collection_consume_evaluation_request_v2(
 p_job uuid,p_lease text,p_request text,p_hash text,p_envelope_hash text,p_hotkey text,
 p_model text,p_route text,p_minimum bigint,p_boot uuid,p_scenario text,
 p_previous_transcript_prefix_sha256 text,p_previous_assistant_content_sha256 text)
RETURNS jsonb LANGUAGE sql VOLATILE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT public.collection_consume_evaluation_request_v1(p_job,p_lease,p_request,p_hash,
   p_envelope_hash,p_hotkey,p_model,p_route,p_minimum,p_boot,j.batch_id,p_scenario,
   p_previous_transcript_prefix_sha256,p_previous_assistant_content_sha256)
 FROM public.collection_jobs j WHERE j.job_id=p_job AND j.batch_id IN (
   'pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa',
   'pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd')
$$;
DO $acl$
DECLARE f regprocedure:='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure;
 had_create boolean:=has_schema_privilege('lab_arena_owner','public','CREATE'); before_acl aclitem[];
BEGIN
 SELECT nspacl INTO before_acl FROM pg_namespace WHERE nspname='public';
 IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
 EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',f);
 EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC,anon,authenticated,service_role,lab_arena_service',f);
 EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO lab_arena_service',f);
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM before_acl
 THEN RAISE EXCEPTION 'public schema privileges changed'; END IF;
END $acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
