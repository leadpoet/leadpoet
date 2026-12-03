-- A provider hold protects the funding key until exact settlement. A signed
-- closed epoch does not owe an emission to a proved unfinished generator.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='45s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

ALTER TABLE public.collection_governed_jobs
 ADD COLUMN IF NOT EXISTS incomplete_generator_sha256 text
 CHECK (incomplete_generator_sha256 ~ '^sha256:[0-9a-f]{64}$'),
 ADD COLUMN IF NOT EXISTS incomplete_generator_proof_epoch bigint
 CHECK (incomplete_generator_proof_epoch >= 0 AND
        ((incomplete_generator_sha256 IS NULL) = (incomplete_generator_proof_epoch IS NULL)));

-- Keep the serialized claim's active-job lookup proportional to active leases.
CREATE INDEX IF NOT EXISTS collection_live_active_liability_ids ON public.collection_jobs(job_id)
 WHERE mode='live' AND status IN ('running','ready');

DO $migration$
DECLARE
 finish_fn regprocedure := 'public.collection_finish_v1(uuid,text,text,jsonb,text,bigint)'::regprocedure;
 liability_fn regprocedure := 'public.collection_epoch_liability_v1(bigint)'::regprocedure;
 body text; attrs jsonb; cutover bigint;
 active_sql text := $old$SELECT j.job_id FROM public.collection_jobs j WHERE j.mode='live' AND (j.accepted_epoch=p_epoch OR j.status IN ('running','ready'))$old$;
 marker text := 'WHERE NOT EXISTS (
    SELECT FROM public.collection_jobs j
    JOIN public.collection_governed_jobs g USING (job_id)
    JOIN public.collection_calls original';
BEGIN
 SELECT pg_get_functiondef(oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE oid=finish_fn AND proowner='lab_arena_owner'::regrole AND prosecdef;
 IF strpos(body,'incomplete_generator_sha256')=0 THEN
  IF cardinality(string_to_array(body,'DECLARE j public.collection_jobs;'))<>2
    OR cardinality(string_to_array(body,' IF j.status<>''running'' THEN'))<>2
    OR cardinality(string_to_array(body,'SET finished_epoch=p_epoch WHERE job_id=p_job;'))<>2 THEN
   RAISE EXCEPTION 'unexpected standing finish predecessor';
  END IF;
  body:=replace(body,'DECLARE j public.collection_jobs;',
    'DECLARE j public.collection_jobs; proof text := p_quality->>''incomplete_generator_sha256'';');
  body:=replace(body,' IF j.status<>''running'' THEN',$proof$
 IF p_quality ? 'incomplete_generator_sha256' THEN
  IF p_status IS DISTINCT FROM 'failed' OR p_artifact IS NOT NULL OR proof IS NULL
    OR proof !~ '^sha256:[0-9a-f]{64}$' OR j.network<>'finney' OR j.netuid<>71
    OR j.mode<>'live' OR j.batch_id !~ '^pool-[0-9a-f]{64}$' OR j.deepline_key_id IS NOT NULL
    OR NOT EXISTS (SELECT FROM public.collection_governed_jobs g WHERE g.job_id=p_job)
    OR NOT EXISTS (SELECT FROM public.collection_registrations r WHERE r.registration_id=j.registration_id
        AND r.miner_hotkey=j.miner_hotkey AND r.mode='live' AND r.consent#>>'{body,task_scope}'='sales_sandbox')
  THEN RETURN jsonb_build_object('error','invalid_outcome'); END IF;
  p_quality := p_quality-'incomplete_generator_sha256';
  IF j.status<>'running' AND NOT EXISTS (SELECT FROM public.collection_governed_jobs g
          WHERE g.job_id=p_job AND g.incomplete_generator_sha256=proof)
  THEN RETURN jsonb_build_object('error','outcome_conflict'); END IF;
 END IF;
 IF j.status<>'running' THEN$proof$);
  body:=replace(body,'SET finished_epoch=p_epoch WHERE job_id=p_job;',
    'SET finished_epoch=p_epoch, incomplete_generator_sha256=proof, incomplete_generator_proof_epoch=CASE WHEN proof IS NOT NULL THEN p_epoch END WHERE job_id=p_job;');
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=finish_fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'standing finish authority changed'; END IF;
 END IF;

 SELECT pg_get_functiondef(oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE oid=liability_fn AND proowner='lab_arena_owner'::regrole AND prosecdef AND provolatile='s';
 IF strpos(body,'/* incomplete_generator_cutover */')>0 THEN RETURN; END IF;
 IF strpos(body,'/* final_nonpayable_cutover */')=0 OR cardinality(string_to_array(body,marker))<>2
  OR cardinality(string_to_array(body,active_sql))<>2
  OR strpos(pg_get_functiondef('public.collection_apply_verified_finalization_v1()'::regprocedure),
            'j.artifact_sha256 IS DISTINCT FROM NEW.interruption_sha256')=0
 THEN RAISE EXCEPTION 'unexpected protected reward recovery or governor predecessor'; END IF;
 SELECT greatest(coalesce((SELECT max(epoch) FROM public.collection_epoch_capacity),0),
                 coalesce((SELECT max(epoch) FROM public.lab_arena_accepted_weight_states
                           WHERE network='finney' AND netuid=71),0)) INTO cutover;
 -- Exclude only the extra *historical* unresolved-call branch. The original
 -- source epoch, currently leased jobs and accepted work still enter the
 -- unchanged relevant-job union. No provider or miner spending row is touched.
 body:=replace(body,active_sql,$active$SELECT j.job_id FROM public.collection_jobs j
   WHERE j.mode='live' AND j.status='accepted' AND j.accepted_epoch=p_epoch
  UNION SELECT j.job_id FROM public.collection_jobs j WHERE j.mode='live' AND j.status IN ('running','ready')$active$);
 -- The unpaid index bounds both sides of this anti-join. Its non-null UUID
 -- result can be hashed once; do not rescan old signed state for each call.
 EXECUTE replace(body,marker,format($liability$
 WHERE u.job_id NOT IN (
    SELECT g.job_id FROM (SELECT DISTINCT job_id FROM public.collection_unsettled_standing_calls) pending
    JOIN public.collection_governed_jobs g ON g.job_id=pending.job_id JOIN public.collection_jobs j ON j.job_id=g.job_id
    JOIN public.lab_arena_accepted_weight_states w
      ON w.network=j.network AND w.netuid=j.netuid AND w.epoch=g.finished_epoch+1
    WHERE p_epoch >= %s /* incomplete_generator_cutover */
      AND g.incomplete_generator_sha256 IS NOT NULL AND g.incomplete_generator_proof_epoch<=p_epoch AND g.finished_epoch<p_epoch
      AND g.budget_epoch<=g.finished_epoch AND j.finished_at<=w.created_at
      AND j.status='failed' AND j.price_microusd=0 AND j.accepted_epoch IS NULL AND j.artifact_sha256 IS NULL
      AND j.network='finney' AND j.netuid=71 AND j.mode='live' AND j.batch_id ~ '^pool-[0-9a-f]{64}$'
      AND w.state_doc#>>'{reward_basis,schema_version}'='leadpoet.collection.fixed_run_quotes.v1'
      AND w.state_doc#>>'{reward_basis,source_epoch}'=g.finished_epoch::text
      AND w.state_doc#>>'{signature,signature_b64}'<>''
 ) AND NOT EXISTS (
    SELECT FROM public.collection_jobs j
    JOIN public.collection_governed_jobs g USING (job_id)
    JOIN public.collection_calls original$liability$,cutover));
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=liability_fn) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'standing governor authority changed'; END IF;
END
$migration$;
COMMIT;
