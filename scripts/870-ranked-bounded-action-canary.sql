-- Freeze a fresh two-job prompt canary. Admission still requires a signed slot.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $register$
DECLARE
 original constant text:='pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa';
 prior constant text:='pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd';
 revised constant text:='pool-50a22ff5f7bd980be308923e983292e7966f47c076e73233894e2bc20ad6edf4';
 marker text:=quote_literal(original)||','||quote_literal(prior)||')';
 extended text:=quote_literal(original)||','||quote_literal(prior)||','||quote_literal(revised)||')';
 f regprocedure; body text; source text; dest text; attrs jsonb; expected integer;
 a public.collection_evaluation_rosters; b public.collection_batches;
BEGIN
 SELECT * INTO STRICT a FROM public.collection_evaluation_rosters WHERE batch_id=prior;
 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(revised,a.namespace,a.purpose,a.route_map,a.slot_caps,a.canary_slots,a.max_unique_requests) ON CONFLICT DO NOTHING;
 IF (SELECT to_jsonb(r)-'created_at'-'batch_id' FROM public.collection_evaluation_rosters r WHERE batch_id=revised)
    IS DISTINCT FROM (to_jsonb(a)-'created_at'-'batch_id') THEN RAISE EXCEPTION 'ranked roster conflict'; END IF;
 SELECT * INTO STRICT b FROM public.collection_batches WHERE batch_id=prior;
 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(revised,b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash) ON CONFLICT DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=revised AND
    (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash) IS NOT DISTINCT FROM
    (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash))
 THEN RAISE EXCEPTION 'ranked batch conflict'; END IF;
 FOR f,expected IN SELECT * FROM (VALUES
  ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
  ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
  ('public.collection_reward_job_guard_v1()'::regprocedure,2),
  ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
  ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
 ) AS targets(fn,n) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,extended))=expected+1 AND strpos(body,marker)=0 THEN CONTINUE; END IF;
  IF cardinality(string_to_array(body,marker))<>expected+1 OR strpos(body,revised)>0
   THEN RAISE EXCEPTION 'unexpected ranked predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'ranked function privileges changed'; END IF;
 END LOOP;
 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 source:=quote_literal(prior)||'::text]';
 dest:=quote_literal(prior)||'::text, '||quote_literal(revised)||'::text]';
 IF strpos(body,revised)=0 THEN
  IF cardinality(string_to_array(body,source))<>2 THEN RAISE EXCEPTION 'unexpected ranked key scope'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope
    CHECK ((%s) AND (batch_id <> %L OR slot IN (0,1))) NOT VALID',replace(body,source,dest),revised);
 END IF;
END $register$;
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
