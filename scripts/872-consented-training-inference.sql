-- One-time bridge from 871's fixed roster to selected, miner-opted-in corrections.
-- No new callable RPC, implicit enrollment, selection, budget or payment.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

-- Only the migration owner can add an approved pair. Keep retired keys so a
-- withdrawn approval can never turn an existing job into an ordinary request.
CREATE TABLE IF NOT EXISTS public.collection_correction_pairs (
 teacher text PRIMARY KEY, teacher_route text NOT NULL,
 control text NOT NULL, control_route text NOT NULL,
 enabled boolean NOT NULL DEFAULT true,
 CHECK (teacher<>control AND teacher ~ '^[a-z0-9._/-]{1,160}$'
        AND control ~ '^[a-z0-9._/-]{1,160}$'
        AND teacher_route ~ '^[a-z0-9._/-]{1,100}$' AND control_route ~ '^[a-z0-9._/-]{1,100}$')
);
DO $owner$
BEGIN
 IF NOT EXISTS (SELECT FROM pg_class WHERE oid='public.collection_correction_pairs'::regclass
  AND relkind='r' AND relowner IN (current_user::regrole,'lab_arena_owner'::regrole)) THEN
   RAISE EXCEPTION '872 unexpected registry owner';
 END IF;
 IF NOT has_schema_privilege('lab_arena_owner','public','CREATE') THEN
   GRANT CREATE ON SCHEMA public TO lab_arena_owner;
   ALTER TABLE public.collection_correction_pairs OWNER TO lab_arena_owner;
   REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 ELSE
   ALTER TABLE public.collection_correction_pairs OWNER TO lab_arena_owner;
 END IF;
END $owner$;
ALTER TABLE public.collection_correction_pairs ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_correction_pairs FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
INSERT INTO public.collection_correction_pairs(teacher,teacher_route,control,control_route)
 VALUES ('thinkingmachines/inkling-2-small','deepinfra/fp4','deepseek/deepseek-v4.1-flash-1017','particle-ai/us/flex')
 ON CONFLICT (teacher) DO NOTHING;
DO $seed$
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_correction_pairs
   WHERE teacher='thinkingmachines/inkling-2-small' AND teacher_route='deepinfra/fp4'
     AND control='deepseek/deepseek-v4.1-flash-1017' AND control_route='particle-ai/us/flex') THEN
   RAISE EXCEPTION '872 correction pair drift';
 END IF;
END $seed$;

CREATE OR REPLACE FUNCTION pg_temp.training_patch(fn regprocedure, old_text text, new_text text, hits int DEFAULT 1)
RETURNS void LANGUAGE plpgsql AS $$
DECLARE src text; prior jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT src,prior
 FROM pg_proc p WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(src,new_text))=hits+1 THEN RETURN; END IF;
 IF cardinality(string_to_array(src,old_text))<>hits+1 OR strpos(src,new_text)>0 THEN
   RAISE EXCEPTION '872 unexpected predecessor for %: %',fn,left(old_text,48);
 END IF;
 EXECUTE replace(src,old_text,new_text);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM prior THEN
   RAISE EXCEPTION '872 changed authority for %',fn;
 END IF;
END $$;

DO $patch$
DECLARE
 claim regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 consume regprocedure:='public.collection_consume_provider_inference_v1(jsonb)'::regprocedure;
BEGIN
 PERFORM pg_temp.training_patch(claim,'uniform_payer_proof boolean := false;',
 $new$uniform_payer_proof boolean := false;
 training_pair public.collection_correction_pairs;$new$);
 PERFORM pg_temp.training_patch(claim,'IF pooled THEN
   IF p_mode IS DISTINCT FROM ''live''',
 $new$IF pooled THEN
   SELECT * INTO training_pair FROM public.collection_correction_pairs WHERE teacher=p_models->>0;
   IF training_pair.teacher IS NOT NULL AND (
       NOT training_pair.enabled OR research_pool OR icp_wave OR ranked_wave
       OR p_models IS DISTINCT FROM jsonb_build_array(training_pair.teacher,training_pair.control,
                                                       training_pair.teacher,training_pair.control)
       OR p_routes IS DISTINCT FROM jsonb_build_object(training_pair.teacher,training_pair.teacher_route,
                                                       training_pair.control,training_pair.control_route)
       OR (p_scenarios->>0 ~ '^P8-s[123][0-9]{7}$') IS NOT TRUE
       OR p_scenarios->>0 ~ '^P8-s[123]0000[23][0-9]{2}$'
       OR p_scenarios IS DISTINCT FROM jsonb_build_array(p_scenarios->>0,p_scenarios->>0,
                                                          p_scenarios->>0,p_scenarios->>0))
   THEN RETURN jsonb_build_object('error','invalid_pool_experiment'); END IF;
   IF p_mode IS DISTINCT FROM 'live'$new$);
 PERFORM pg_temp.training_patch(claim,
 $old$'thinkingmachines/inkling-2-mini','thinkingmachines/inkling-2-small')
        OR (m.id='thinkingmachines/inkling-2-small' AND (
            research_pool OR icp_wave OR ranked_wave
            OR p_models IS DISTINCT FROM '["thinkingmachines/inkling-2-small","deepseek/deepseek-v4.1-flash-1017",
                                           "thinkingmachines/inkling-2-small","deepseek/deepseek-v4.1-flash-1017"]'::jsonb
            OR p_routes IS DISTINCT FROM '{"thinkingmachines/inkling-2-small":"deepinfra/fp4",
                                          "deepseek/deepseek-v4.1-flash-1017":"particle-ai/us/flex"}'::jsonb
            OR (p_scenarios->>0 ~ '^P8-s[123][0-9]{7}$') IS NOT TRUE
            OR p_scenarios->>0 ~ '^P8-s[123]0000[23][0-9]{2}$'
            OR p_scenarios IS DISTINCT FROM jsonb_build_array(p_scenarios->>0,p_scenarios->>0,
                                                               p_scenarios->>0,p_scenarios->>0)))$old$,
 $new$'thinkingmachines/inkling-2-mini')
        AND m.id IS DISTINCT FROM training_pair.teacher$new$);
 PERFORM pg_temp.training_patch(claim,
 $old$IF p_models ? 'thinkingmachines/inkling-2-small' AND NOT EXISTS ($old$,
 $new$-- A parked control must also stop the teacher. Never change operator holds.
 IF training_pair.teacher IS NOT NULL AND training_pair.control=public.collection_unavailable_flash_v1()
 THEN RETURN NULL; END IF;
 IF training_pair.teacher IS NOT NULL AND NOT EXISTS ($new$);
 -- Both priority and fallback must skip non-consenting grants before the lease.
 PERFORM pg_temp.training_patch(claim,
 $old$AND (NOT icp_wave OR o.ciphertext_b64 LIKE 'lov1.%')$old$,
 $new$AND (NOT icp_wave OR o.ciphertext_b64 LIKE 'lov1.%')
     AND (training_pair.teacher IS NULL OR (o.ciphertext_b64 LIKE 'lov1.%'
       AND r.consent#>>'{body,provider_inference_consent,scope}'='leadpoet.provider_inference.v1'
       AND r.consent#>'{body,provider_inference_consent,opt_in}'='true'::jsonb
       AND r.consent#>>'{body,provider_inference_consent,model}' IN ('*',generator)))$new$,2);

 -- The authenticated working-credential RPC already validates the lease and
 -- worker startup. Only selected training workers need the signed registration.
 PERFORM pg_temp.training_patch('public.collection_working_credential_v1(uuid,text,text)'::regprocedure,
 $old$ credential:=public.collection_credential_v1(p_job,p_token_hash,p_provider);$old$,
 $new$ credential:=public.collection_credential_v1(p_job,p_token_hash,
   CASE WHEN p_provider='training' THEN 'openrouter' ELSE p_provider END);
 IF p_provider='training' AND credential IS NOT NULL THEN
   SELECT credential || jsonb_build_object('inference_registration',r.consent) INTO credential
   FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
   JOIN public.collection_registrations r ON r.registration_id=j.registration_id
   JOIN public.collection_correction_pairs q ON q.teacher=b.models->>0 AND q.enabled
   WHERE j.job_id=p_job AND r.revoked_at IS NULL AND j.mode='live'
     AND j.batch_id LIKE 'pool-%' AND r.consent#>>'{body,provider_inference_consent,model}' IN ('*',j.model);
 END IF;$new$);

 -- Preserve canonical generate-N IDs used by billing, recovery and training replay.
 -- A paired job cannot be sent through either the legacy or untyped API.
 PERFORM pg_temp.training_patch('public.collection_consume_vault_call_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure,
 $old$IF p_request LIKE 'eval-%' OR p_request LIKE 'inference-%' OR EXISTS ($old$,
 $new$IF EXISTS (SELECT FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
             JOIN public.collection_correction_pairs q ON q.teacher=b.models->>0 WHERE j.job_id=p_job)
    OR p_request LIKE 'eval-%' OR p_request LIKE 'inference-%' OR EXISTS ($new$);
 PERFORM pg_temp.training_patch(consume,
 $old$OR p_claim->>'request' !~ '^inference-[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$'$old$,
 $new$OR (CASE WHEN p_claim ? 'training' THEN
           p_claim->>'request' !~ '^generate-[1-9][0-9]{0,8}$'
           OR p_claim#>>'{training,schema}' IS DISTINCT FROM 'provider_inference.training_chat.v1'
           OR p_claim#>>'{training,effort}' IS DISTINCT FROM 'low'
        ELSE p_claim->>'request' !~ '^inference-[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$' END)$new$);
 PERFORM pg_temp.training_patch(consume,
 $old$ -- Only a real, currently selected subnet slot may use this authority.$old$,
 $new$ IF p_claim ? 'training' THEN
   IF NOT EXISTS (
     SELECT FROM public.collection_batches b JOIN public.collection_correction_pairs q ON q.teacher=b.models->>0
     WHERE b.batch_id=j.batch_id AND q.enabled AND b.batch_id LIKE 'pool-%'
       AND b.models=jsonb_build_array(q.teacher,q.control,q.teacher,q.control)
       AND j.model=b.models->>j.slot::integer
       AND p_claim#>'{training,catalog}'=to_jsonb(j.model=q.control)
       AND v_provider_route=CASE WHEN j.model=q.teacher THEN q.teacher_route ELSE q.control_route END
   ) THEN RETURN NULL; END IF;
 ELSIF EXISTS (SELECT FROM public.collection_batches b JOIN public.collection_correction_pairs q
               ON q.teacher=b.models->>0 WHERE b.batch_id=j.batch_id) THEN RETURN NULL;
 END IF;
 -- Only a real, currently selected subnet slot may use this authority.$new$);
 PERFORM pg_temp.training_patch(consume,
 $old$RETURN jsonb_build_object('authorized',true,'boot',v_boot,'request_hash',v_request_hash);$old$,
 $new$RETURN jsonb_build_object('authorized',true,'boot',v_boot,'request_hash',v_request_hash)
   || CASE WHEN p_claim ? 'training' THEN jsonb_build_object('observe_credit',coalesce(dispatch->'observe_credit'='true'::jsonb,false))
           ELSE '{}'::jsonb END;$new$);
END $patch$;
COMMIT;
