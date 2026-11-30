-- Unregistered higher-ranked draws have no confirmed cap. Their protected
-- floor is one microdollar. A positively funded integer grant cannot fit below it.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
  fn regprocedure := 'public.collection_phase_grant_map_v1(text)'::regprocedure;
  spare regprocedure := 'public.collection_spare_grants_v1(bigint)'::regprocedure;
  original text;
  definition text;
  attributes jsonb;
  revised text := $body$
 WITH ranks AS (
   SELECT DISTINCT s.work_rank FROM public.collection_selected_slots s
   WHERE (p_batch IS NULL OR s.batch_id=p_batch) AND s.work_rank>0
 ), floors AS MATERIALIZED (
   SELECT r.work_rank,
     CASE WHEN EXISTS (
       SELECT FROM public.collection_selected_slots h
       WHERE h.work_rank<r.work_rank AND NOT EXISTS (
         SELECT FROM public.collection_batches b WHERE b.batch_id=h.batch_id)
     ) THEN 1 ELSE (
       SELECT min(CASE WHEN h.draw_cap IS NULL OR
                     (b.budgets->>(b.models->>h.slot))::bigint IS DISTINCT FROM h.draw_cap
                     THEN 1 ELSE h.draw_cap END)
       FROM public.collection_selected_slots h
       LEFT JOIN public.collection_batches b USING(batch_id)
       WHERE h.work_rank<r.work_rank AND NOT EXISTS (
         SELECT FROM public.collection_jobs j WHERE j.batch_id=h.batch_id AND j.slot=h.slot
           AND j.status IN ('accepted','rejected','failed'))
     ) END AS floor
   FROM ranks r
 )
 SELECT jsonb_object_agg(work_rank::text, CASE WHEN floor=1
   THEN '{"keys":{},"normal":0,"maximum":0}'::jsonb ELSE public.collection_spare_grants_v1(floor) END)
 FROM floors WHERE floor IS NOT NULL
$body$;
BEGIN
  SELECT p.prosrc,pg_get_functiondef(fn),to_jsonb(p)-'prosrc' INTO STRICT original,definition,attributes
  FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
  IF NOT EXISTS (SELECT FROM pg_proc p WHERE p.oid=spare AND p.proowner='lab_arena_owner'::regrole
        AND p.prosecdef AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=
        '57db542009bf6e74a3d258097e514a22c8fbdeb594efa132166be97bc7c3a2bd') THEN
    RAISE EXCEPTION 'unexpected standing spare-grant rules';
  END IF;
  IF original=revised THEN RETURN; END IF;
  IF encode(sha256(convert_to(original,'UTF8')),'hex')<>
        'e00131cba65d2ab4daee2cb84681a225958c8d6e1747c9d5746b8d6b6fabc280' THEN
    RAISE EXCEPTION 'unexpected standing rank rules';
  END IF;
  -- Every issued job references a registered batch, so no unregistered draw
  -- can have a terminal job that would make its unknown cap irrelevant.
  EXECUTE replace(definition,original,revised);
  IF NOT EXISTS (SELECT FROM pg_proc p WHERE p.oid=fn AND p.prosrc=revised
                  AND to_jsonb(p)-'prosrc'=attributes) THEN
    RAISE EXCEPTION 'standing rank function identity changed';
  END IF;
END;
$migration$;
COMMIT;
