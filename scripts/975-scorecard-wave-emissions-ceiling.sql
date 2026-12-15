-- The scorecard roster can be queued in full. Admission, under the existing
-- governed claim lock, reserves the ENTIRE available wave plus every pending
-- job at 150,000 x 1.30. Hold on any failed dispatch or missing bill.
-- A pre-admission zero with no vault grant cannot have reached the model.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $install$
DECLARE
 f constant regprocedure:='public.collection_evaluation_release_v1(text)'::regprocedure;
 batch constant text:='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384';
 body text; attrs jsonb;
 marker constant text:=E'   RETURN NEXT;\n END LOOP;';
 guard text;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
 guard:=format($gate$   IF p_batch=%L AND cardinality(eligible_slots)>0 THEN
     IF aged_unknown<>0 OR unresolved OR (interrupted>0 AND interrupted<>(
       SELECT count(*) FROM public.collection_jobs j
       WHERE j.batch_id=p_batch AND j.mode='live' AND j.status='failed'
         AND j.artifact_sha256 IS NOT NULL AND NOT EXISTS (
           SELECT FROM public.collection_vault_dispatches d WHERE d.job_id=j.job_id)
         AND (SELECT count(*)=1 AND count(*) FILTER (WHERE c.provider='openrouter'
                AND c.request_id='eval-0' AND r.http_status=0 AND r.cost_microusd=0
                AND r.provider_id IS NULL)=1
              FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r
                USING(job_id,request_id) WHERE c.job_id=j.job_id)
     )) THEN
       reason:='receipt_review'; eligible_slots:='{}';
     ELSIF NOT (
       SELECT count(*)=measured AND count(DISTINCT j.job_id)=measured
          AND count(*) FILTER (WHERE c.provider='openrouter' AND c.key_id IS NOT NULL
              AND r.http_status=200 AND r.cost_microusd BETWEEN 1 AND 150000
              AND r.provider_id IS NOT NULL AND j.reward_rate_bps=13000)=measured
          AND coalesce(sum(ceil(r.cost_microusd*1.30)),0)
              + (pending+cardinality(eligible_slots))*195000 <= 30000000
       FROM public.collection_jobs j
       LEFT JOIN public.collection_calls c ON c.job_id=j.job_id
       LEFT JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
       WHERE j.batch_id=p_batch AND j.mode='live' AND j.status='accepted'
     ) THEN
       reason:='scorecard_budget_or_bill'; eligible_slots:='{}';
     END IF;
   END IF;
$gate$,batch);
 IF strpos(body,guard||marker)>0 THEN RETURN; END IF;
 IF strpos(body,batch)=0 OR strpos(body,'scorecard_budget_or_bill')>0
    OR cardinality(string_to_array(body,marker))<>2
    OR strpos(body,'active AS (SELECT min(slot/20) AS wave FROM remaining)')=0
 THEN RAISE EXCEPTION 'unexpected scorecard wave policy predecessor'; END IF;
 EXECUTE replace(body,marker,guard||marker);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'scorecard wave guard privileges changed'; END IF;
END $install$;
COMMIT;
