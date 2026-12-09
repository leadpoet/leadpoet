-- Short-circuit stale provider-credit rank-floor scans and compute per-rank
-- floors in one pass across collection_selected_slots.
--
-- When every OpenRouter credit observation is older than 15 minutes (for
-- example after a cold start or idle gap), collection_hint_lower_ranks_closed_v1
-- delegates to collection_phase_grant_map_v1(NULL), while the reviewed
-- collection_spare_grants_v1(bigint) body returns maximum=0 for every non-null
-- floor because fresh_rooms is empty. Avoid scanning hundreds of thousands of
-- selected slots once per lower rank in that cold-start state: find the lowest
-- rank with any unfinished non-held draw via one indexed probe, and fall back
-- to a single-pass GROUP BY work_rank floor calculation whenever fresh provider
-- rooms exist or collection_spare_grants_v1 changes.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE phase_floor_acl_890 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $patch$
DECLARE
 phase regprocedure:='public.collection_phase_grant_map_v1(text)'::regprocedure;
 hint regprocedure:='public.collection_hint_lower_ranks_closed_v1()'::regprocedure;
 claim regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 original_phase constant text:='8692b6eb106318fc245d3eb30957277c48f888bae4c9ac125e3aa7ecd3b9042d';
 updated_phase text;
 current_phase text;
 new_prosrc constant text:=$body$
 WITH ranks AS MATERIALIZED (
   SELECT DISTINCT s.work_rank FROM public.collection_selected_slots s
   WHERE (p_batch IS NULL OR s.batch_id=p_batch) AND s.work_rank>0
 ), top_rank AS MATERIALIZED (
   SELECT max(work_rank) AS max_r,
          CASE WHEN max(work_rank) IS NOT NULL THEN
            NOT EXISTS(SELECT FROM pg_proc sp WHERE sp.oid='public.collection_spare_grants_v1(bigint)'::regprocedure
                       AND encode(sha256(convert_to(sp.prosrc,'UTF8')),'hex')='d064a1cc1a70007e6ed3261590fb8b67f4e38caf558865e1d5cda53269546c12')
            OR EXISTS(SELECT FROM public.collection_provider_rooms_v1() WHERE provider_room>0)
          ELSE false END AS use_exact_floors,
          CASE WHEN max(work_rank) IS NOT NULL
               THEN public.collection_held_evaluation_draws_v1() END AS held,
          CASE WHEN max(work_rank) IS NOT NULL
               THEN public.collection_unavailable_flash_v1() END AS flash
   FROM ranks
 ), missing_rank AS MATERIALIZED (
   SELECT min(s.work_rank) AS min_r
   FROM public.collection_selected_slots s CROSS JOIN top_rank t
   WHERE t.max_r IS NOT NULL AND s.work_rank<t.max_r
     AND NOT EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id=s.batch_id)
 ), stale_min_rank AS MATERIALIZED (
   SELECT (
     SELECT h.work_rank
     FROM (
       SELECT * FROM public.collection_selected_slots
       WHERE work_rank<t.max_r ORDER BY work_rank,draw_cap,batch_id DESC,slot DESC OFFSET 0
     ) h
     LEFT JOIN LATERAL (SELECT models FROM public.collection_batches b WHERE b.batch_id=h.batch_id OFFSET 0) b ON true
     WHERE NOT coalesce((t.held->h.batch_id) ? h.slot::text,false)
       AND (b.models->>h.slot IS NULL OR b.models->>h.slot IS DISTINCT FROM t.flash
            OR EXISTS (SELECT FROM public.collection_jobs started
                       WHERE started.batch_id=h.batch_id AND started.slot=h.slot
                         AND started.status IN ('running','ready') OFFSET 0))
       AND NOT EXISTS (
         SELECT FROM public.collection_jobs j WHERE j.batch_id=h.batch_id AND j.slot=h.slot
           AND j.status IN ('accepted','rejected','failed') OFFSET 0)
     LIMIT 1
   ) AS min_w
   FROM top_rank t WHERE NOT t.use_exact_floors AND t.max_r IS NOT NULL
 ), exact_per_rank AS MATERIALIZED (
   SELECT h.work_rank AS w,
          min(CASE WHEN h.draw_cap IS NULL OR
                        (b.budgets->>(b.models->>h.slot))::bigint IS DISTINCT FROM h.draw_cap
                   THEN 1::bigint ELSE h.draw_cap END) AS rank_floor
   FROM public.collection_selected_slots h
   CROSS JOIN top_rank t
   LEFT JOIN public.collection_batches b USING(batch_id)
   WHERE t.use_exact_floors AND t.max_r IS NOT NULL AND h.work_rank<t.max_r
     AND NOT coalesce((t.held->h.batch_id) ? h.slot::text,false)
     AND (b.models->>h.slot IS NULL OR b.models->>h.slot IS DISTINCT FROM t.flash
          OR EXISTS (SELECT FROM public.collection_jobs started
                     WHERE started.batch_id=h.batch_id AND started.slot=h.slot
                       AND started.status IN ('running','ready')))
     AND NOT EXISTS (
       SELECT FROM public.collection_jobs j WHERE j.batch_id=h.batch_id AND j.slot=h.slot
         AND j.status IN ('accepted','rejected','failed'))
   GROUP BY h.work_rank
 ), floors AS MATERIALIZED (
   SELECT r.work_rank,
     CASE WHEN (SELECT min_r FROM missing_rank)<r.work_rank THEN 1::bigint
          WHEN NOT (SELECT use_exact_floors FROM top_rank) THEN (SELECT 1::bigint FROM stale_min_rank WHERE min_w<r.work_rank)
          ELSE (SELECT min(rank_floor) FROM exact_per_rank fp WHERE fp.w<r.work_rank)
     END AS floor
   FROM ranks r
 ), rooms AS MATERIALIZED (
   SELECT floor, CASE WHEN floor=1 THEN '{"keys":{},"normal":0,"maximum":0}'::jsonb
               ELSE public.collection_spare_grants_v1(floor) END AS room
   FROM (SELECT DISTINCT floor FROM floors WHERE floor IS NOT NULL) distinct_floors
 )
 SELECT jsonb_object_agg(work_rank::text,room) FROM floors JOIN rooms USING(floor)
$body$;
 phase_attrs jsonb;
 caller regprocedure;
 caller_def text;
 caller_attrs jsonb;
BEGIN
 updated_phase:=encode(sha256(convert_to(new_prosrc,'UTF8')),'hex');
 SELECT encode(sha256(convert_to(p.prosrc,'UTF8')),'hex'),to_jsonb(p)-'prosrc'
 INTO STRICT current_phase,phase_attrs
 FROM pg_proc p WHERE p.oid=phase AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='s';

 IF current_phase NOT IN (original_phase,updated_phase) THEN
   RAISE EXCEPTION 'unexpected collection_phase_grant_map_v1 predecessor %',current_phase;
 END IF;

 IF current_phase=original_phase THEN
   EXECUTE format(
     'CREATE OR REPLACE FUNCTION public.collection_phase_grant_map_v1(p_batch text) RETURNS jsonb LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS %L',
     new_prosrc
   );
 END IF;

 IF (SELECT encode(sha256(convert_to(p.prosrc,'UTF8')),'hex') FROM pg_proc p WHERE p.oid=phase)<>updated_phase
    OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=phase) IS DISTINCT FROM phase_attrs THEN
   RAISE EXCEPTION 'collection_phase_grant_map_v1 authority or body differs';
 END IF;

 FOREACH caller IN ARRAY ARRAY[hint,claim] LOOP
   SELECT pg_get_functiondef(caller),to_jsonb(p)-'prosrc' INTO STRICT caller_def,caller_attrs
   FROM pg_proc p WHERE p.oid=caller AND p.proowner='lab_arena_owner'::regrole;
   IF cardinality(string_to_array(caller_def,updated_phase))=2 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(caller_def,original_phase))<>2 THEN
     RAISE EXCEPTION 'unexpected phase-floor pin predecessor in %',caller;
   END IF;
   EXECUTE replace(caller_def,original_phase,updated_phase);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=caller) IS DISTINCT FROM caller_attrs
      OR cardinality(string_to_array((SELECT prosrc FROM pg_proc WHERE oid=caller),updated_phase))<>2 THEN
     RAISE EXCEPTION 're-pinned caller authority changed in %',caller;
   END IF;
 END LOOP;

 IF NOT (SELECT had_create FROM phase_floor_acl_890) THEN
   REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM phase_floor_acl_890) THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $patch$;

COMMIT;
