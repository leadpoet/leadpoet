-- Reimburse settled provider usage from a verified route interruption.
--
-- The job remains failed.  This is a receipt-level adjustment, not a second
-- accepted-job path: the owner proves the private interruption, while this
-- migration proves the immutable job, funding key, provider receipt, route
-- hold and open epoch budget.  Unknown receipts remain held and can be added
-- by a later owner reconciliation in a later open epoch.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE reimbursement_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE IF NOT EXISTS public.collection_interrupted_reimbursements (
 job_id uuid NOT NULL,
 request_id text NOT NULL,
 source_epoch bigint NOT NULL CHECK(source_epoch>=0),
 miner_hotkey text NOT NULL,
 interruption_sha256 text NOT NULL CHECK(interruption_sha256 ~ '^sha256:[0-9a-f]{64}$'),
 cause text NOT NULL CHECK(cause IN ('CollectionRouteBackoff','CollectionCallError')),
 cost_microusd bigint NOT NULL CHECK(cost_microusd>0),
 reward_microusd bigint NOT NULL CHECK(reward_microusd>=0),
 reward_rate_bps integer NOT NULL CHECK(reward_rate_bps BETWEEN 10000 AND 20000),
 recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 PRIMARY KEY(job_id,request_id),
 FOREIGN KEY(job_id,request_id) REFERENCES public.collection_calls(job_id,request_id)
);
CREATE INDEX IF NOT EXISTS collection_interrupted_reimbursements_epoch
 ON public.collection_interrupted_reimbursements(source_epoch,miner_hotkey);
CREATE INDEX IF NOT EXISTS collection_interrupted_reimbursements_job
 ON public.collection_interrupted_reimbursements(job_id);
ALTER TABLE public.collection_interrupted_reimbursements OWNER TO lab_arena_owner;
ALTER TABLE public.collection_interrupted_reimbursements ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_interrupted_reimbursements
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
DO $trigger$
BEGIN
 IF NOT EXISTS(SELECT FROM pg_trigger
               WHERE tgrelid='public.collection_interrupted_reimbursements'::regclass
                 AND tgname='collection_interrupted_reimbursements_immutable') THEN
  CREATE TRIGGER collection_interrupted_reimbursements_immutable
   BEFORE UPDATE OR DELETE ON public.collection_interrupted_reimbursements
   FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();
 END IF;
END $trigger$;

-- The final liability query is deliberately patched, rather than replaced:
-- migration 851's signed non-payable cutover remains authoritative.  An
-- adjustment is admitted only after the source epoch has been closed, so it
-- cannot overlap the source job's ordinary unfinished-job hold.
DO $liability$
DECLARE
 fn regprocedure:='public.collection_epoch_liability_v1(bigint)'::regprocedure;
 body text; attrs jsonb;
 marker constant text := 'SELECT coalesce(sum(CASE';
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole
  AND p.prosecdef AND p.provolatile='s';
 IF strpos(body,'collection_interrupted_reimbursements')=0 THEN
  IF cardinality(string_to_array(body,marker))<>2 THEN
   RAISE EXCEPTION 'unexpected standing liability source';
  END IF;
  body:=replace(body,marker,
    'SELECT coalesce((SELECT sum(r.reward_microusd) FROM public.collection_interrupted_reimbursements r WHERE r.source_epoch=p_epoch),0)::bigint + coalesce(sum(CASE');
  -- The replacement above preserves the original CASE aggregate and adds
  -- the immutable reimbursement total to its SELECT expression.
  IF cardinality(string_to_array(body,'::bigint FROM amounts'))<>2 THEN
   RAISE EXCEPTION 'unexpected standing liability aggregate';
  END IF;
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'standing liability authority changed'; END IF;
 END IF;
END $liability$;

-- Owner-only admission.  p_apply=false performs all the same checks without
-- writing, so the bounded operator command has a safe preview mode.
CREATE OR REPLACE FUNCTION public.collection_reimbursement_receipts_v1(p_job uuid)
RETURNS TABLE(request_id text,created_at timestamptz,cost_microusd bigint)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $receipts$
 SELECT c.request_id,c.created_at,r.cost_microusd
 FROM public.collection_calls c
 JOIN public.collection_call_receipts r USING(job_id,request_id)
 JOIN public.collection_jobs j USING(job_id)
 JOIN public.collection_keys k ON k.key_id=c.key_id
 WHERE c.job_id=p_job AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
   AND k.registration_id=j.registration_id AND k.miner_hotkey=j.miner_hotkey
   AND r.cost_microusd>0 AND r.provider_id IS NOT NULL AND r.http_status IN (200,429)
   AND r.cost_microusd<=c.reserved_microusd
   AND NOT EXISTS(SELECT FROM public.collection_interrupted_reimbursements prior
                  WHERE prior.job_id=c.job_id AND prior.request_id=c.request_id)
   AND NOT EXISTS(SELECT FROM public.collection_call_receipts other
                  WHERE other.provider_id=r.provider_id
                    AND (other.job_id,other.request_id)<>(r.job_id,r.request_id))
$receipts$;
ALTER FUNCTION public.collection_reimbursement_receipts_v1(uuid) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_reimbursement_receipts_v1(uuid)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_reimburse_verified_interruption_v1(
 p_proofs jsonb, p_apply boolean DEFAULT true)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $fn$
DECLARE
 item jsonb; j public.collection_jobs; g public.collection_governed_jobs;
 job uuid; proof text; batch text; cause text; source_epoch bigint;
 target bigint; known bigint:=0; amount bigint:=0; recorded integer:=0;
 already integer:=0; eligible integer:=0; skipped integer:=0; pending integer:=0;
 inserted bigint; rate integer; job_known bigint; job_amount bigint; job_pending integer;
 prior_cost bigint; prior_reward bigint; prior_known bigint; prior_amount bigint;
 projected bigint; baseline_liability bigint;
BEGIN
 IF jsonb_typeof(p_proofs) IS DISTINCT FROM 'array'
    OR jsonb_array_length(p_proofs)>256 THEN
  RAISE EXCEPTION 'invalid interruption proof batch';
 END IF;
 IF p_apply IS NULL THEN RAISE EXCEPTION 'invalid reimbursement mode'; END IF;
 IF EXISTS(
   SELECT 1 FROM (
     SELECT item.value->>'job' AS job FROM jsonb_array_elements(p_proofs) item
     WHERE item.value ? 'job'
   ) duplicate_jobs
   GROUP BY duplicate_jobs.job HAVING count(*)>1
 ) THEN RAISE EXCEPTION 'duplicate interruption proof job'; END IF;
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_reward_epoch:reimburse',0));
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_logging_findings',0));
 -- A compensation is quoted in the next state for the latest open source
 -- epoch.  The previous quote must already be signed before a failed job can
 -- release its old hold.
 SELECT c.epoch,c.target_limit_microusd INTO source_epoch,target
 FROM public.collection_epoch_capacity c
 WHERE c.epoch=(SELECT max(epoch) FROM public.collection_epoch_capacity)
   AND c.validated_at>clock_timestamp()-interval '5 minutes'
   AND EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w
              WHERE w.network='finney' AND w.netuid=71 AND w.epoch=c.epoch)
   AND NOT EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w
                  WHERE w.network='finney' AND w.netuid=71 AND w.epoch>c.epoch);
 IF source_epoch IS NULL THEN
  RETURN jsonb_build_object('eligible',0,'recorded',0,'reimbursed',0,'skipped',jsonb_array_length(p_proofs));
 END IF;
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_reward_epoch:'||source_epoch::text,0));
 baseline_liability:=public.collection_epoch_liability_v1(source_epoch);
 projected:=baseline_liability;

 FOR item IN SELECT value FROM jsonb_array_elements(p_proofs) LOOP
  BEGIN
   job:=NULLIF(item->>'job','')::uuid;
   proof:=item->>'proof'; batch:=item->>'batch'; cause:=item->>'cause';
   IF job IS NULL OR proof IS NULL OR proof !~ '^sha256:[0-9a-f]{64}$'
      OR batch IS NULL OR cause IS NULL OR cause NOT IN ('CollectionRouteBackoff','CollectionCallError') THEN
    skipped:=skipped+1; CONTINUE;
   END IF;
   SELECT * INTO STRICT j FROM public.collection_jobs x WHERE x.job_id=job FOR UPDATE;
   SELECT * INTO STRICT g FROM public.collection_governed_jobs x WHERE x.job_id=job;
   IF j.network<>'finney' OR j.netuid<>71 OR j.mode<>'live'
      OR j.batch_id IS DISTINCT FROM batch OR j.batch_id !~ '^pool-[0-9a-f]{64}$'
      OR j.status<>'failed' OR j.price_microusd<>0 OR j.accepted_epoch IS NOT NULL
      OR j.artifact_sha256 IS NOT NULL OR j.deepline_key_id IS NOT NULL
      OR j.quality IS DISTINCT FROM '{}'::jsonb OR g.finished_epoch IS NULL
      OR g.finished_epoch>=source_epoch
      OR g.budget_epoch>=source_epoch
      OR g.incomplete_generator_sha256 IS DISTINCT FROM proof
      OR g.incomplete_generator_proof_epoch IS NULL
      OR g.incomplete_generator_proof_epoch<g.finished_epoch
      OR g.incomplete_generator_proof_epoch>source_epoch
      OR NOT EXISTS(SELECT FROM public.collection_registrations r
                    WHERE r.registration_id=j.registration_id
                      AND r.miner_hotkey=j.miner_hotkey AND r.mode='live'
                      AND r.consent#>>'{body,task_scope}'='sales_sandbox')
      OR NOT EXISTS(SELECT FROM public.lab_arena_accepted_weight_states closed
                    WHERE closed.network='finney' AND closed.netuid=71
                      AND closed.epoch=g.finished_epoch+1
                      AND closed.state_doc#>>'{reward_basis,schema_version}'=
                          'leadpoet.collection.fixed_run_quotes.v1'
                      AND closed.state_doc#>>'{reward_basis,source_epoch}'=g.finished_epoch::text
                      AND closed.state_doc#>>'{signature,signature_b64}'<>'')
      OR EXISTS(SELECT FROM public.collection_interrupted_reimbursements r
                WHERE r.job_id=j.job_id AND r.interruption_sha256<>proof) THEN
    skipped:=skipped+1; CONTINUE;
   END IF;
   -- The pinned terminal event proves the broker refused a reservation for
   -- route_backoff. The live route table overwrites old holds. For a generic
   -- exception, independently require a unique final miner call with HTTP 429.
   IF cause='CollectionCallError' AND NOT EXISTS(
      SELECT FROM public.collection_calls c
      JOIN public.collection_call_receipts r USING(job_id,request_id)
      WHERE c.job_id=j.job_id AND c.provider='openrouter'
        AND c.key_id=j.openrouter_key_id AND r.http_status=429
        AND NOT EXISTS(SELECT FROM public.collection_calls later
                       WHERE later.job_id=c.job_id AND later.request_id<>c.request_id
                         AND later.created_at>=c.created_at)) THEN
    skipped:=skipped+1; CONTINUE;
   END IF;
   rate:=j.reward_rate_bps;
   IF rate IS NULL OR rate NOT BETWEEN 10000 AND 20000 THEN
    skipped:=skipped+1; CONTINUE;
   END IF;
   SELECT coalesce(sum(r.cost_microusd),0),coalesce(sum(r.reward_microusd),0)
    INTO prior_cost,prior_reward
   FROM public.collection_interrupted_reimbursements r
   WHERE r.job_id=j.job_id;
   SELECT coalesce(count(*),0) INTO job_pending
   FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
   WHERE c.job_id=j.job_id AND c.provider='openrouter'
     AND (r.cost_microusd IS NULL OR r.provider_id IS NULL OR r.http_status NOT IN (200,429));
   SELECT coalesce(sum(receipts.cost_microusd),0)
    INTO job_known
   FROM public.collection_reimbursement_receipts_v1(j.job_id) receipts;
   job_amount:=greatest(ceil((prior_cost+job_known)::numeric*rate/10000)::bigint-prior_reward,0);
   IF NOT p_apply AND projected+job_amount>target THEN
    skipped:=skipped+1; CONTINUE;
   END IF;
   known:=known+job_known; amount:=amount+job_amount; pending:=pending+job_pending;
   IF job_known=0 THEN
    IF prior_cost>0 THEN already:=already+1; eligible:=eligible+1;
    ELSE skipped:=skipped+1; END IF;
    CONTINUE;
   END IF;
   eligible:=eligible+1;
   IF p_apply THEN
    WITH ordered AS (
      SELECT receipts.*,
        sum(receipts.cost_microusd) OVER(ORDER BY receipts.created_at,receipts.request_id
          ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) cumulative_cost
      FROM public.collection_reimbursement_receipts_v1(j.job_id) receipts
    ), deltas AS (
      SELECT o.*,
        coalesce(lag(o.cumulative_cost) OVER(ORDER BY o.created_at,o.request_id),0) prior_new_cost
      FROM ordered o
    )
    /* ordered is already the single paid-receipt qualification path. */
    INSERT INTO public.collection_interrupted_reimbursements
      (job_id,request_id,source_epoch,miner_hotkey,interruption_sha256,cause,
       cost_microusd,reward_microusd,reward_rate_bps)
    SELECT j.job_id,d.request_id,source_epoch,j.miner_hotkey,proof,cause,
           d.cost_microusd,
           greatest(
             ceil((prior_cost+d.cumulative_cost)::numeric*rate/10000)::bigint
             - CASE WHEN d.prior_new_cost=0 THEN prior_reward
                    ELSE ceil((prior_cost+d.prior_new_cost)::numeric*rate/10000)::bigint END,
             0),rate
    FROM deltas d
    ON CONFLICT(job_id,request_id) DO NOTHING;
    GET DIAGNOSTICS inserted=ROW_COUNT;
    recorded:=recorded+inserted;
    IF inserted=0 THEN already:=already+1; END IF;
    IF public.collection_epoch_liability_v1(source_epoch)>target THEN
      RAISE EXCEPTION 'reimbursement exceeds open epoch budget';
    END IF;
   ELSE
    -- Preview reports the amount but never mutates the append-only ledger.
    projected:=projected+job_amount;
   END IF;
  EXCEPTION WHEN no_data_found OR invalid_text_representation THEN
   skipped:=skipped+1;
  END;
 END LOOP;
 RETURN jsonb_build_object('eligible',eligible,'recorded',recorded,'reimbursed',recorded,
   'already_recorded',already,'skipped',skipped,'known_microusd',known,
   'amount_microusd',amount,'unpriced_calls',pending,'source_epoch',source_epoch);
END $fn$;
ALTER FUNCTION public.collection_reimburse_verified_interruption_v1(jsonb,boolean) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_reimburse_verified_interruption_v1(jsonb,boolean)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- During signing the state guard evaluates all open earnings under the logging
-- lock. Membership in the signed payee set freezes that decision per epoch.
-- Recompute amounts from the receipt ledger even when replaying signed history.
CREATE OR REPLACE FUNCTION public.collection_reimbursement_payable_v1(
 p_source_epoch bigint,p_hotkey text)
RETURNS boolean LANGUAGE sql STABLE STRICT SECURITY INVOKER SET search_path=pg_catalog AS $eligible$
 SELECT coalesce((
   SELECT coalesce((w.state_doc#>'{reward_basis,quotes_microusd}') ? p_hotkey,false)
   FROM public.lab_arena_accepted_weight_states w
   WHERE w.network='finney' AND w.netuid=71 AND w.epoch=p_source_epoch+1
 ), NOT EXISTS (
   SELECT FROM public.collection_open_logging_findings_v1() f WHERE f.miner_hotkey=p_hotkey
 ))
$eligible$;
ALTER FUNCTION public.collection_reimbursement_payable_v1(bigint,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_reimbursement_payable_v1(bigint,text)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- Include one aggregate adjustment per failed job in the signed quote.  The
-- row-kind and interruption hash make the quote digest sensitive to the new
-- ledger while preserving the existing accepted/payee and logging rules.
CREATE OR REPLACE FUNCTION public.collection_reward_quotes_v1(p_epoch bigint) RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $quotes$
 WITH signed AS MATERIALIZED (
  SELECT EXISTS(SELECT FROM public.lab_arena_accepted_weight_states
   WHERE network='finney' AND netuid=71 AND epoch=p_epoch) AS closed
 ), banned AS MATERIALIZED (
  SELECT DISTINCT f.miner_hotkey FROM public.collection_open_logging_findings_v1() f, signed
  WHERE NOT signed.closed
 ), earned AS MATERIALIZED (
  SELECT j.job_id,share.miner_hotkey,share.price_microusd,j.artifact_sha256,
         'accepted'::text kind,
         concat_ws('|',j.job_id,share.miner_hotkey,share.price_microusd,j.artifact_sha256) digest_line
  FROM public.collection_jobs j CROSS JOIN LATERAL public.collection_job_payees_v1(j) share
  WHERE j.network='finney' AND j.netuid=71 AND j.status='accepted' AND j.mode='live'
    AND j.accepted_epoch=p_epoch-1
    AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x
                   WHERE x.job_id=j.job_id AND x.miner_hotkey=share.miner_hotkey)
    AND NOT EXISTS(SELECT FROM banned b WHERE b.miner_hotkey=share.miner_hotkey)
  UNION ALL
  SELECT r.job_id,r.miner_hotkey,sum(r.reward_microusd),max(r.interruption_sha256),
         'interrupted'::text kind,
         concat_ws('|','interrupted',r.job_id,r.miner_hotkey,sum(r.reward_microusd),max(r.interruption_sha256)) digest_line
  FROM public.collection_interrupted_reimbursements r
  JOIN public.collection_jobs j USING(job_id)
  WHERE r.source_epoch=p_epoch-1 AND j.status='failed' AND j.mode='live'
    AND public.collection_reimbursement_payable_v1(r.source_epoch,r.miner_hotkey)
  GROUP BY r.job_id,r.miner_hotkey
 ), totals AS (
  SELECT miner_hotkey,sum(price_microusd) amount FROM earned GROUP BY miner_hotkey
 )
 SELECT jsonb_build_object('schema_version','leadpoet.collection.fixed_run_quotes.v1',
  'source_epoch',p_epoch-1,'job_count',count(DISTINCT job_id),
  'quotes_microusd',coalesce((SELECT jsonb_object_agg(miner_hotkey,amount) FROM totals),'{}'::jsonb),
  'job_set_sha256',encode(sha256(convert_to(coalesce(string_agg(
    digest_line,E'\n' ORDER BY job_id,miner_hotkey,kind),''),'UTF8')),'hex'))
 FROM earned
$quotes$;

ALTER FUNCTION public.collection_reward_quotes_v1(bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_reward_quotes_v1(bigint)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_reward_quotes_v1(bigint)
 TO lab_arena_service;
DO $restore_acl$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.reimbursement_schema_acl) THEN
  REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
    IS DISTINCT FROM (SELECT nspacl FROM pg_temp.reimbursement_schema_acl) THEN
  RAISE EXCEPTION 'schema authority changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
