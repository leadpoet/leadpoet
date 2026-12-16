-- Reduce history before evaluating route, grant and release hints. No leases,
-- approvals or worker privileges change. The governed claim remains authoritative.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $install$
DECLARE
 f constant regprocedure:='public.collection_hint_slots_v1()'::regprocedure;
 before_hash constant text:='5764af6d34635317b51f95fc7f911bea68ecaa1f2a3e4db58128ff93d401b30f';
 after_hash constant text:='bb03717d55dff87b5573ed27c02f1a2b09a16fdc2cd18658aad2a38f2a370141';
 attrs jsonb;
 digest text;
BEGIN
 SELECT to_jsonb(p)-'prosrc',encode(sha256(convert_to(prosrc,'UTF8')),'hex') INTO STRICT attrs,digest
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole
   AND NOT p.prosecdef AND p.provolatile='s' AND p.proconfig=ARRAY['search_path=pg_catalog'];
 IF digest=after_hash THEN RETURN; END IF;
 IF digest<>before_hash THEN RAISE EXCEPTION 'unexpected slot hint predecessor'; END IF;
 IF NOT EXISTS(SELECT FROM pg_proc p WHERE p.oid='public.collection_phase_grant_map_v1(text)'::regprocedure
   AND encode(sha256(convert_to(prosrc,'UTF8')),'hex')='930d3faae977559e9bee4f223daa33de02692c1d056542afe8363f38c250b104')
 THEN RAISE EXCEPTION 'verify the grant map contains only positive ranks'; END IF;

 CREATE OR REPLACE FUNCTION public.collection_hint_slots_v1()
 RETURNS TABLE(batch_id text,model text)
 LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $eligible$
 WITH pending AS MATERIALIZED (
   SELECT s.batch_id,s.slot FROM public.collection_selected_slots s
   WHERE NOT EXISTS (SELECT FROM public.collection_jobs j
                     WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot))
   UNION ALL
   -- Migration 976 can reopen exactly these two slots. Pass them through
   -- the original proof below even if they already have a recorded attempt.
   SELECT s.batch_id,s.slot FROM public.collection_selected_slots s
   WHERE s.batch_id='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384'
     AND s.slot IN (6,21)
 ), candidates AS MATERIALIZED (
   SELECT s.batch_id,s.slot,s.work_rank,s.draw_cap FROM pending p JOIN public.collection_selected_slots s USING(batch_id,slot)
 ), caps AS MATERIALIZED (
    -- The native grant map only has keys for strictly positive ranks.
    SELECT CASE WHEN NOT EXISTS (SELECT FROM candidates WHERE work_rank>0) THEN NULL
                WHEN public.collection_hint_lower_ranks_closed_v1()
                THEN '{"1":{"maximum":0},"2":{"maximum":0},"3":{"maximum":0}}'::jsonb
                ELSE public.collection_phase_grant_map_v1(NULL) END rooms,
           CASE WHEN EXISTS(SELECT FROM public.collection_selected_slots WHERE work_rank>0)
                THEN public.collection_pool_fundable_v1() END max_available
 )
 SELECT DISTINCT s.batch_id,b.models->>s.slot
 FROM candidates s CROSS JOIN caps
 LEFT JOIN public.collection_batches b ON b.batch_id=s.batch_id
 WHERE NOT coalesce(((SELECT public.collection_held_evaluation_draws_v1())->s.batch_id) ? s.slot::text,false)
   AND NOT EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)
     AND CASE WHEN j.batch_id='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384'
       AND j.slot IN (6,21) AND j.attempt=1 AND j.status='failed'
       THEN NOT arena_ops.scorecard_undelivered_v1(j.slot) ELSE true END)
   AND (b.models->>s.slot IS NULL OR b.models->>s.slot IS DISTINCT FROM (SELECT public.collection_unavailable_flash_v1()))
   AND (caps.max_available IS NULL OR s.draw_cap IS NULL OR s.draw_cap<=caps.max_available OR b.batch_id IS NULL)
   AND (caps.rooms->s.work_rank::text IS NULL OR s.draw_cap<=(caps.rooms->s.work_rank::text->>'maximum')::bigint)
$eligible$;

 IF NOT EXISTS(SELECT FROM pg_proc p WHERE p.oid=f AND to_jsonb(p)-'prosrc'=attrs
   AND encode(sha256(convert_to(prosrc,'UTF8')),'hex')=after_hash)
 THEN RAISE EXCEPTION 'slot hint source or privileges changed unexpectedly'; END IF;
END $install$;
COMMIT;
