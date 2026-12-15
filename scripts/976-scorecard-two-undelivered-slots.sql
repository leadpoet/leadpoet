-- One more lease for the two original SN71 scorecards that never left the queue.
-- Their first jobs, funding, failed artifacts and receipts remain immutable.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE OR REPLACE FUNCTION arena_ops.scorecard_undelivered_v1(p_slot bigint)
RETURNS boolean LANGUAGE sql STABLE STRICT SET search_path=pg_catalog AS $proof$
 SELECT EXISTS (
   SELECT FROM public.collection_jobs j
   WHERE j.batch_id='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384'
     AND j.slot=p_slot AND j.mode='live' AND j.attempt=1 AND j.status='failed'
     AND j.artifact_sha256 IS NOT NULL AND j.model='anthropic/claude-opus-5.5'
     AND j.price_microusd=0 AND j.budget_microusd=150000 AND j.reward_rate_bps=13000
     AND NOT EXISTS(SELECT FROM public.collection_jobs next_job
                    WHERE (next_job.batch_id,next_job.slot)=(j.batch_id,j.slot) AND next_job.attempt<>1)
     AND NOT EXISTS(SELECT FROM public.collection_vault_dispatches d WHERE d.job_id=j.job_id)
     AND (SELECT count(*)=1 AND count(*) FILTER (
           WHERE c.provider='openrouter' AND c.request_id='eval-0' AND c.key_id IS NOT NULL
             AND c.request_hash=CASE p_slot
               WHEN 6 THEN 'eba57548ab61a27f00c891df9e1e9785680f36824ff8cab19597635553e431da'
               WHEN 21 THEN 'fd92f08d9231f47b821cbee7b292263b0d781d712d9792511e175e69be563c05' END
             AND r.http_status=0 AND r.provider_id IS NULL AND r.cost_microusd=0
             AND r.response_hash='e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855')=1
          FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r
            USING(job_id,request_id) WHERE c.job_id=j.job_id)
 )
$proof$;
ALTER FUNCTION arena_ops.scorecard_undelivered_v1(bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.scorecard_undelivered_v1(bigint) FROM PUBLIC;

DO $install$
DECLARE
 batch constant text:='pool-19bc4d2455ac432bc0ba0c2d267a68ce08c7410465cc1d47483b3db954d2e384';
 claim constant regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 gate constant regprocedure:='public.collection_evaluation_release_v1(text)'::regprocedure;
 item record; body text; attrs jsonb; patch text; predicate text; prior text;
BEGIN
 IF EXISTS(SELECT FROM pg_proc p, LATERAL aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
           WHERE p.oid='arena_ops.scorecard_undelivered_v1(bigint)'::regprocedure AND a.grantee<>p.proowner)
 THEN RAISE EXCEPTION 'unexpected recovery helper privilege'; END IF;
 IF NOT EXISTS(SELECT FROM pg_proc WHERE oid=gate AND strpos(prosrc,'scorecard_budget_or_bill')>0)
    OR NOT EXISTS(SELECT FROM pg_proc WHERE oid=claim AND strpos(prosrc,'public.collection_evaluation_release_v1(p_batch)')>0
                  AND strpos(prosrc,'(n=ANY(release_slots)) IS NOT TRUE')>0)
 THEN RAISE EXCEPTION 'missing scorecard admission or cost ceiling'; END IF;

 -- All discovery and selection paths must agree on which original failures
 -- count as issued. Billing and history continue to see every physical job.
 FOR item IN SELECT * FROM (VALUES
   (gate, 'j', 'WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)'),
   ('public.collection_held_evaluation_draws_v1()'::regprocedure, 'j', 'WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)'),
   ('public.collection_hint_slots_v1()'::regprocedure, 'j', 'WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)'),
   ('public.collection_pool_pack_state_v1(text,integer)'::regprocedure, 'collection_jobs', 'FROM public.collection_jobs WHERE batch_id=p_batch'),
   (claim, 'taken', 'WHERE taken.batch_id=s.batch_id AND taken.slot=s.slot'),
   (claim, 'j', 'WHERE (j.batch_id,j.slot)=(front.batch_id,front.slot)'),
   (claim, 'claimed', 'WHERE claimed.batch_id=p_batch AND claimed.slot=candidate.slot'),
   (claim, 'issue', 'INSERT INTO public.collection_jobs(job_id,batch_id,mode,registration_id'),
   ('public.collection_evaluation_job_guard_v1()'::regprocedure, 'guard', 'NEW.attempt IS DISTINCT FROM 1')
 ) AS edits(fn,kind,marker) LOOP
   SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
   FROM pg_proc p WHERE p.oid=item.fn AND p.proowner='lab_arena_owner'::regrole;
   IF item.kind='issue' THEN
     patch:=format($issue$IF p_batch=%L AND n IN (6,21) AND arena_ops.scorecard_undelivered_v1(n) THEN
   attempt_number:=2;
 END IF;
 %s$issue$,batch,item.marker);
   ELSIF item.kind='guard' THEN
     patch:=format('(%s AND (NEW.attempt=2 AND NEW.batch_id=%L AND NEW.slot IN (6,21) AND arena_ops.scorecard_undelivered_v1(NEW.slot)) IS NOT TRUE)',item.marker,batch);
   ELSE
     predicate:=format($test$CASE WHEN %1$I.batch_id=%2$L AND %1$I.slot IN (6,21) AND %1$I.attempt=1 AND %1$I.status='failed' THEN NOT arena_ops.scorecard_undelivered_v1(%1$I.slot) ELSE true END$test$,item.kind,batch);
     patch:=item.marker||' AND '||predicate;
   END IF;
   IF strpos(body,patch)>0 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(body,item.marker))<>2
   THEN RAISE EXCEPTION 'unexpected scorecard delivery predecessor in %',item.fn; END IF;
   EXECUTE replace(body,item.marker,patch);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=item.fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'scorecard delivery function privileges changed'; END IF;
 END LOOP;

 -- Keep the unique (batch,slot,attempt) and one-active-slot indexes. The
 -- insert trigger above independently requires proof for each second lease.
 SELECT pg_get_expr(conbin,conrelid) INTO STRICT prior FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_jobs_check5' AND contype='c';
 IF strpos(prior,batch)=0 THEN
   IF prior<>$old$((attempt = 1) OR ((mode = 'pilot'::text) AND (attempt = 2)))$old$
   THEN RAISE EXCEPTION 'unexpected collection attempt policy'; END IF;
   ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_jobs_check5;
   EXECUTE format($check$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_jobs_check5
     CHECK (%s OR (mode='live' AND batch_id=%L AND slot IN (6,21) AND attempt=2
       AND model='anthropic/claude-opus-5.5' AND budget_microusd=150000
       AND (price_microusd=0 OR (status='accepted' AND price_microusd BETWEEN 1 AND 195000))
       AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$check$,prior,batch);
 END IF;
END $install$;
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_jobs_check5;
