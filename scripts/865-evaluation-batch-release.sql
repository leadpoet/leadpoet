-- Limit the two finite, two-arm evaluation rosters at the existing funded writer.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE release_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- One row per frozen route. The operator and the allocator read the same decision.
-- Each roster has precisely one slot per (model, case), with two adjacent arms.
CREATE OR REPLACE FUNCTION public.collection_evaluation_release_v1(p_batch text)
RETURNS TABLE(model text, reason text, failure_kind text, measured integer, interrupted integer,
              pending integer, probe_after timestamptz, eligible_slots bigint[])
LANGUAGE plpgsql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $release$
DECLARE
 job record; issue text; recent text[]; tripped boolean; failed_probe boolean; unresolved boolean;
 first_wave integer; open_slots bigint[]; ranked_canary_pending boolean;
BEGIN
 IF p_batch NOT IN ('pool-e1230b4a3b15ef6dbf9646881e33235e67ed1b9161f7d46541c4609034b3183d',
                    'pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa')
 THEN RETURN; END IF;
 ranked_canary_pending:=p_batch='pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa'
   AND NOT public.collection_evaluation_canary_complete_v1(p_batch);
 FOR model IN SELECT DISTINCT m FROM public.collection_batches b,
       LATERAL jsonb_array_elements_text(b.models) AS slots(m) WHERE b.batch_id=p_batch ORDER BY m
 LOOP
   recent:='{}'; tripped:=false; failed_probe:=false; unresolved:=false;
   measured:=0; interrupted:=0; pending:=0; probe_after:=NULL; failure_kind:=NULL;
   FOR job IN
     SELECT j.job_id,j.status,j.finished_at,j.created_at,j.quality,j.artifact_sha256,
            bills.unknown,bills.dispatched,bills.http_error
     FROM public.collection_jobs j
     LEFT JOIN LATERAL (
       SELECT bool_or(r.cost_microusd IS NULL) AS unknown,
              bool_or(d.job_id IS NOT NULL) AS dispatched,
              max(r.http_status) FILTER (WHERE r.http_status>=400) AS http_error
       FROM public.collection_calls c
       LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
       LEFT JOIN public.collection_vault_dispatches d USING(job_id,request_id)
       WHERE c.job_id=j.job_id AND c.key_id IS NOT NULL
     ) bills ON true
     WHERE j.batch_id=p_batch AND j.mode='live' AND j.model=collection_evaluation_release_v1.model
     ORDER BY j.finished_at NULLS LAST,j.created_at,j.slot
   LOOP
     IF job.status IN ('running','ready') THEN pending:=pending+1; CONTINUE; END IF;
     unresolved:=unresolved OR coalesce(job.unknown,false);
     IF job.status='accepted' AND job.artifact_sha256 IS NOT NULL AND
        job.quality='{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb THEN
       -- The existing settlement guard proves the original bill and artifact.
       -- The task score is deliberately absent from the release decision.
       measured:=measured+1; issue:='measured';
     ELSE
       interrupted:=interrupted+1;
       issue:=CASE WHEN job.unknown THEN 'unsettled_charge'
                   WHEN job.http_error IS NOT NULL THEN 'http_'||job.http_error
                   WHEN coalesce(job.dispatched,false) THEN 'post_dispatch_failure'
                   ELSE 'no_dispatch' END;
     END IF;
     IF tripped THEN
       -- Jobs already in flight when we tripped drain before a probe. A fresh,
       -- selected case started after that quiet period is the sole recovery probe.
       IF job.created_at>=probe_after AND NOT EXISTS (
         SELECT FROM public.collection_jobs prior WHERE prior.batch_id=p_batch
           AND prior.model=collection_evaluation_release_v1.model AND prior.job_id<>job.job_id
           AND prior.created_at<=job.created_at AND coalesce(prior.finished_at,'infinity')>job.created_at
       ) THEN
         IF issue='measured' THEN
           tripped:=false; recent:='{}'; failure_kind:=NULL; probe_after:=NULL;
         ELSE
           failed_probe:=true;
         END IF;
       END IF;
       IF tripped THEN probe_after:=job.finished_at+interval '15 minutes'; END IF;
       CONTINUE;
     END IF;
     recent:=array_append(recent,issue);
     IF cardinality(recent)>10 THEN recent:=recent[2:11]; END IF;
     IF issue<>'measured' AND
        ((SELECT count(*) FROM unnest(recent) entry WHERE entry=issue)>=3 OR
         (cardinality(recent)=10 AND NOT 'measured'=ANY(recent))) THEN
       tripped:=true; failure_kind:=issue; probe_after:=job.finished_at+interval '15 minutes';
     END IF;
   END LOOP;

   -- Sparse owner selections may start in any wave. An outstanding lease still
   -- holds its wave if an operator subsequently removes the slot from selection.
   WITH remaining AS (
     SELECT s.slot::bigint AS slot,true AS unissued FROM public.collection_selected_slots s
     JOIN public.collection_batches b ON b.batch_id=s.batch_id
     WHERE s.batch_id=p_batch AND b.models->>s.slot=collection_evaluation_release_v1.model
       AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot))
     UNION ALL
     SELECT j.slot,false FROM public.collection_jobs j WHERE j.batch_id=p_batch
       AND j.model=collection_evaluation_release_v1.model AND j.status IN ('running','ready')
   ), active AS (SELECT min(slot/20) AS wave FROM remaining)
   SELECT active.wave,coalesce(array_agg(r.slot ORDER BY r.slot) FILTER (WHERE r.unissued),'{}')
   INTO first_wave,open_slots FROM active LEFT JOIN remaining r ON r.slot/20=active.wave GROUP BY active.wave;

   eligible_slots:='{}';
   IF unresolved THEN reason:='unsettled_charge';
   ELSIF failed_probe THEN reason:='probe_failed_review';
   ELSIF tripped AND pending>0 THEN reason:='draining_or_probing';
   ELSIF tripped AND statement_timestamp()<probe_after THEN reason:='cooldown';
   ELSIF first_wave IS NULL THEN reason:='selection_exhausted';
   ELSIF cardinality(open_slots)=0 THEN reason:='awaiting_wave';
   ELSIF tripped THEN reason:='one_probe'; eligible_slots:=open_slots[1:1];
   ELSE reason:='wave_open'; eligible_slots:=open_slots;
   END IF;
   IF ranked_canary_pending AND cardinality(eligible_slots)>0 THEN
     eligible_slots:=ARRAY(SELECT s FROM unnest(eligible_slots) s WHERE s<2);
     IF cardinality(eligible_slots)=0 THEN reason:='required_canary'; END IF;
   END IF;
   RETURN NEXT;
 END LOOP;
END $release$;
ALTER FUNCTION public.collection_evaluation_release_v1(text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_evaluation_release_v1(text)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- An unissued draw behind the release gate cannot take a lease or reserve the
-- last eligible grant. The normal funding floors still protect every live job.
CREATE OR REPLACE FUNCTION public.collection_held_evaluation_draws_v1() RETURNS jsonb
LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $held$
 WITH unissued AS MATERIALIZED (
   SELECT s.batch_id,s.slot FROM public.collection_selected_slots s
   WHERE s.batch_id IN ('pool-e1230b4a3b15ef6dbf9646881e33235e67ed1b9161f7d46541c4609034b3183d',
                        'pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa')
     AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot))
 ), released AS MATERIALIZED (
   SELECT b.batch_id,s.slot FROM (SELECT DISTINCT batch_id FROM unissued) b
   CROSS JOIN LATERAL public.collection_evaluation_release_v1(b.batch_id) r
   CROSS JOIN LATERAL unnest(r.eligible_slots) s(slot)
 ), held AS (
   SELECT u.batch_id,jsonb_object_agg(u.slot::text,true) slots FROM unissued u
   WHERE NOT EXISTS (SELECT FROM released r WHERE (r.batch_id,r.slot)=(u.batch_id,u.slot))
   GROUP BY u.batch_id
 )
 SELECT coalesce(jsonb_object_agg(batch_id,slots),'{}'::jsonb) FROM held
$held$;
ALTER FUNCTION public.collection_held_evaluation_draws_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_held_evaluation_draws_v1()
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

DO $install$
DECLARE
 fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 phase regprocedure:='public.collection_phase_grant_map_v1(text)'::regprocedure;
 original_phase constant text:='0247625d645f285a0abad745e21abaae0177a1adaf55da101fc0660b95c8d9ff';
 updated_phase text; body text; attrs jsonb; marker text; replacement text; target regprocedure;
BEGIN
 -- Keep the native floor and the two optimizations that pin its exact body in
 -- agreement. Compute the new pin only from the reviewed predecessor.
 SELECT prosrc INTO STRICT body FROM pg_proc WHERE oid=phase;
 marker:='LEFT JOIN public.collection_batches b USING(batch_id)
       WHERE h.work_rank<r.work_rank';
 replacement:=marker||$floor$
         AND NOT coalesce(((SELECT public.collection_held_evaluation_draws_v1())->h.batch_id) ? h.slot::text,false)$floor$;
 IF cardinality(string_to_array(body,marker))<>2 OR
    encode(sha256(convert_to(replace(body,replacement,marker),'UTF8')),'hex')<>original_phase
 THEN RAISE EXCEPTION 'unexpected rank floor predecessor'; END IF;
 updated_phase:=encode(sha256(convert_to(replace(replace(body,replacement,marker),marker,replacement),'UTF8')),'hex');
 FOR target,marker,replacement IN SELECT * FROM (VALUES
   (phase,marker,replacement),
   ('public.collection_hint_lower_ranks_closed_v1()'::regprocedure,original_phase,updated_phase),
   ('public.collection_hint_lower_ranks_closed_v1()'::regprocedure,'WHERE s.work_rank=0 AND s.draw_cap>0',
    'WHERE s.work_rank=0 AND NOT coalesce(((SELECT public.collection_held_evaluation_draws_v1())->s.batch_id) ? s.slot::text,false) AND s.draw_cap>0'),
   ('public.collection_hint_slots_v1()'::regprocedure,'WHERE NOT EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot))',
    'WHERE NOT coalesce(((SELECT public.collection_held_evaluation_draws_v1())->s.batch_id) ? s.slot::text,false)
   AND NOT EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot))')
 ) patches LOOP
   SELECT pg_get_functiondef(target),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
   FROM pg_proc p WHERE p.oid=target AND p.proowner='lab_arena_owner'::regrole AND p.provolatile='s';
   IF cardinality(string_to_array(body,replacement))=2 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected release predecessor in %',target; END IF;
   EXECUTE replace(body,marker,replacement);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=target) IS DISTINCT FROM attrs THEN
     RAISE EXCEPTION 'release authority changed in %',target;
   END IF;
 END LOOP;
 SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='v';
 FOR marker,replacement IN SELECT * FROM (VALUES
   (original_phase,updated_phase),
   ('scenario text; job public.collection_jobs;', 'release_slots bigint[]; scenario text; job public.collection_jobs;'),
   ('     IF open_lanes>=tier_count THEN RETURN NULL; END IF;', $gate$     IF open_lanes>=tier_count THEN RETURN NULL; END IF;
     IF icp_wave OR ranked_wave THEN
       SELECT coalesce(array_agg(s),'{}') INTO release_slots
       FROM public.collection_evaluation_release_v1(p_batch) arm, unnest(arm.eligible_slots) s;
       IF cardinality(release_slots)=0 THEN RETURN NULL; END IF;
     END IF;$gate$),
   ('AND (NOT icp_wave OR EXISTS (SELECT FROM public.collection_selected_slots chosen',
    'AND (NOT (icp_wave OR ranked_wave) OR candidate.slot=ANY(release_slots)) AND (NOT icp_wave OR EXISTS (SELECT FROM public.collection_selected_slots chosen'),
   (' IF p_expected_model IS NULL THEN RETURN jsonb_build_object(''model'',generator); END IF;',
    $gate$ IF (icp_wave OR ranked_wave) AND (n=ANY(release_slots)) IS NOT TRUE THEN RETURN NULL; END IF;
 IF p_expected_model IS NULL THEN RETURN jsonb_build_object('model',generator); END IF;$gate$)
 ) patches LOOP
   IF cardinality(string_to_array(body,replacement))=2 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected evaluation claim predecessor near %',left(marker,50); END IF;
   body:=replace(body,marker,replacement);
 END LOOP;
 EXECUTE body;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
   RAISE EXCEPTION 'governed claim authority changed';
 END IF;
 IF NOT (SELECT had_create FROM pg_temp.release_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.release_acl) THEN
   RAISE EXCEPTION 'schema authority changed';
 END IF;
END $install$;
COMMIT;
