-- Pay settled miner-funded usage on standing jobs that do not finish accepted.
--
-- A standing job that fails, is rejected or expires after this migration credits
-- each settled call on its own funding keys to the key owner at the job's signed
-- rate. Credits enter the epoch the job finished in, where the liability already
-- holds that spend, or the next open epoch when a receipt arrives late. The job
-- keeps its status and stays out of training and export. Signed epochs never
-- change: the ledger only ever receives rows for an unsigned source epoch.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE settled_usage_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE IF NOT EXISTS public.collection_settled_usage_credits (
 job_id uuid NOT NULL,
 request_id text NOT NULL,
 source_epoch bigint NOT NULL CHECK(source_epoch>=0),
 miner_hotkey text NOT NULL,
 key_id uuid NOT NULL REFERENCES public.collection_keys(key_id),
 cost_microusd bigint NOT NULL CHECK(cost_microusd>0),
 reward_microusd bigint NOT NULL CHECK(reward_microusd>0),
 reward_rate_bps integer NOT NULL CHECK(reward_rate_bps BETWEEN 10000 AND 20000),
 recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 PRIMARY KEY(job_id,request_id),
 FOREIGN KEY(job_id,request_id) REFERENCES public.collection_calls(job_id,request_id)
);
CREATE INDEX IF NOT EXISTS collection_settled_usage_credits_epoch
 ON public.collection_settled_usage_credits(source_epoch,miner_hotkey);
-- Jobs that finished before this migration keep their original outcome.
CREATE TABLE IF NOT EXISTS public.collection_settled_usage_cutover (
 singleton boolean PRIMARY KEY DEFAULT true CHECK(singleton),
 cutover_at timestamptz NOT NULL
);
INSERT INTO public.collection_settled_usage_cutover(singleton,cutover_at)
 VALUES (true,clock_timestamp()) ON CONFLICT (singleton) DO NOTHING;

DO $tables$
DECLARE t regclass;
BEGIN
 FOREACH t IN ARRAY ARRAY['public.collection_settled_usage_credits'::regclass,
                          'public.collection_settled_usage_cutover'::regclass] LOOP
  EXECUTE format('ALTER TABLE %s OWNER TO lab_arena_owner',t);
  EXECUTE format('ALTER TABLE %s ENABLE ROW LEVEL SECURITY',t);
  EXECUTE format('REVOKE ALL ON %s FROM PUBLIC,anon,authenticated,service_role,lab_arena_service',t);
  IF NOT EXISTS(SELECT FROM pg_trigger WHERE tgrelid=t AND tgname='collection_settled_usage_immutable') THEN
   EXECUTE format('CREATE TRIGGER collection_settled_usage_immutable BEFORE UPDATE OR DELETE ON %s
     FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1()',t);
  END IF;
 END LOOP;
END $tables$;

-- Credit every settled, verified call on the job's own funding keys that has no
-- credit yet. Receipts follow the bill's own identity rules (own key, nonzero
-- cost within the reservation, unique provider id, signed vault dispatch for
-- standing Deepline calls). A non-200 reply that carries a cost was still paid.
CREATE OR REPLACE FUNCTION public.collection_credit_settled_usage_v1(p_job uuid)
RETURNS integer LANGUAGE plpgsql VOLATILE SECURITY DEFINER
SET search_path=pg_catalog SET lock_timeout='500ms' AS $fn$
DECLARE
 j public.collection_jobs; g public.collection_governed_jobs;
 fresh jsonb; reward bigint; source bigint; latest bigint; target bigint; attempt integer;
BEGIN
 SELECT * INTO j FROM public.collection_jobs x WHERE x.job_id=p_job;
 IF NOT FOUND OR j.network<>'finney' OR j.netuid<>71 OR j.mode<>'live'
    OR j.batch_id IS NULL OR j.batch_id !~ '^pool-[0-9a-f]{64}$'
    OR j.status NOT IN ('failed','rejected') OR j.accepted_epoch IS NOT NULL
    OR j.reward_rate_bps IS NULL OR j.reward_rate_bps NOT BETWEEN 10000 AND 20000
    OR j.finished_at IS NULL
    OR j.finished_at < (SELECT c.cutover_at FROM public.collection_settled_usage_cutover c)
    OR current_setting('transaction_isolation')<>'read committed' THEN
  RETURN 0;
 END IF;
 -- Serialize with the owner-run interruption reimbursement and with other credits
 -- for this job; later statements then see their committed rows.
 PERFORM FROM public.collection_jobs x WHERE x.job_id=p_job FOR UPDATE;
 IF EXISTS(SELECT FROM public.collection_interrupted_reimbursements r WHERE r.job_id=p_job) THEN
  RETURN 0;
 END IF;
 SELECT * INTO g FROM public.collection_governed_jobs x WHERE x.job_id=p_job;
 IF NOT FOUND OR g.finished_epoch IS NULL THEN RETURN 0; END IF;

 WITH eligible AS (
  SELECT c.request_id,c.created_at,c.key_id,k.miner_hotkey,r.cost_microusd AS cost
  FROM public.collection_calls c
  JOIN public.collection_call_receipts r USING(job_id,request_id)
  JOIN public.collection_keys k ON k.key_id=c.key_id
  WHERE c.job_id=j.job_id
    AND ((c.provider='openrouter' AND c.key_id=j.openrouter_key_id)
      OR (c.provider='deepline' AND c.key_id=j.deepline_key_id))
    AND r.cost_microusd>0 AND r.cost_microusd<=c.reserved_microusd
    AND r.provider_id ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$'
    AND NOT EXISTS(SELECT FROM public.collection_settled_usage_credits s
                   WHERE (s.job_id,s.request_id)=(c.job_id,c.request_id))
    AND NOT EXISTS(SELECT FROM public.collection_call_receipts other
                   WHERE other.provider_id=r.provider_id
                     AND (other.job_id,other.request_id)<>(r.job_id,r.request_id))
    AND (c.provider<>'deepline' OR EXISTS(
     SELECT FROM public.collection_vault_dispatches d
     WHERE (d.job_id,d.request_id)=(c.job_id,c.request_id)
       AND d.receipt->>'signature' ~ '^[a-f0-9]+$' AND d.receipt->>'public_key' ~ '^(02|03)[a-f0-9]{64}$'
       AND d.receipt#>>'{document,boot_id}'=d.boot::text
       AND d.receipt#>>'{document,standing_job}'=c.job_id::text
       AND d.receipt#>>'{document,standing_request}'=c.request_id
       AND d.receipt#>>'{document,provider}'=c.provider AND d.receipt#>>'{document,outcome}'='response'
       AND d.receipt#>>'{document,request_sha256}'=c.request_hash
       AND d.receipt#>>'{document,response_sha256}'=r.response_hash
       AND d.receipt#>>'{document,response_status}'=r.http_status::text
       AND d.receipt#>>'{document,deepline_request_id}'=r.provider_id))
 ), prior AS (
  SELECT s.miner_hotkey,sum(s.cost_microusd) AS cost FROM public.collection_settled_usage_credits s
  WHERE s.job_id=j.job_id GROUP BY s.miner_hotkey
 ), ordered AS (
  SELECT e.*,coalesce(p.cost,0)+sum(e.cost) OVER (PARTITION BY e.miner_hotkey
          ORDER BY e.created_at,e.request_id) AS cumulative
  FROM eligible e LEFT JOIN prior p USING(miner_hotkey)
 )
 SELECT jsonb_agg(jsonb_build_object('request_id',o.request_id,'key_id',o.key_id,
          'miner_hotkey',o.miner_hotkey,'cost',o.cost,
          'reward',ceil(o.cumulative::numeric*j.reward_rate_bps/10000)
                  -ceil((o.cumulative-o.cost)::numeric*j.reward_rate_bps/10000))),
        sum(ceil(o.cumulative::numeric*j.reward_rate_bps/10000)
            -ceil((o.cumulative-o.cost)::numeric*j.reward_rate_bps/10000))
   INTO fresh,reward FROM ordered o;
 IF fresh IS NULL THEN RETURN 0; END IF;

 -- Use the finish epoch while its quote is unsigned: its liability already holds
 -- this spend. Otherwise use the next open epoch, within its signed capacity.
 -- Never wait on a signer: a held epoch lock means that epoch is being signed.
 SELECT max(w.epoch) INTO latest FROM public.lab_arena_accepted_weight_states w
 WHERE w.network='finney' AND w.netuid=71;
 source:=greatest(g.finished_epoch,coalesce(latest,g.finished_epoch));
 FOR attempt IN 1..4 LOOP
  -- The signature check runs after the lock, in its own statement and snapshot.
  IF pg_try_advisory_xact_lock(hashtextextended('collection_reward_epoch:'||(source+1)::text,0)) THEN
   EXIT WHEN NOT EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w
                        WHERE w.network='finney' AND w.netuid=71 AND w.epoch>=source+1);
  END IF;
  IF attempt=4 THEN RETURN 0; END IF;
  source:=source+1;
 END LOOP;
 IF source<>g.finished_epoch THEN
  SELECT c.target_limit_microusd INTO target FROM public.collection_epoch_capacity c WHERE c.epoch=source;
  IF target IS NULL OR public.collection_epoch_liability_v1(source)+reward>target THEN RETURN 0; END IF;
 END IF;

 INSERT INTO public.collection_settled_usage_credits
  (job_id,request_id,source_epoch,miner_hotkey,key_id,cost_microusd,reward_microusd,reward_rate_bps)
 SELECT j.job_id,f->>'request_id',source,f->>'miner_hotkey',(f->>'key_id')::uuid,
        (f->>'cost')::bigint,(f->>'reward')::bigint,j.reward_rate_bps
 FROM jsonb_array_elements(fresh) f;
 RETURN jsonb_array_length(fresh);
END $fn$;
ALTER FUNCTION public.collection_credit_settled_usage_v1(uuid) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_credit_settled_usage_v1(uuid)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- Crediting must never block finishing or lease expiry: either would halt the
-- pool. A failure is reported and left to the sweep below.
CREATE OR REPLACE FUNCTION public.collection_credit_settled_usage_trigger_v1()
RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $fn$
BEGIN
 BEGIN
  PERFORM public.collection_credit_settled_usage_v1(NEW.job_id);
 EXCEPTION WHEN OTHERS THEN
  RAISE WARNING 'settled usage credit deferred for job %: %',NEW.job_id,SQLSTATE;
 END;
 RETURN NULL;
END $fn$;
ALTER FUNCTION public.collection_credit_settled_usage_trigger_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_credit_settled_usage_trigger_v1()
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- Finishing and lease expiry set finished_epoch after the job's final status.
DROP TRIGGER IF EXISTS collection_credit_settled_usage_on_finish ON public.collection_governed_jobs;
CREATE TRIGGER collection_credit_settled_usage_on_finish
 AFTER UPDATE OF finished_epoch ON public.collection_governed_jobs
 FOR EACH ROW WHEN (OLD.finished_epoch IS NULL AND NEW.finished_epoch IS NOT NULL)
 EXECUTE FUNCTION public.collection_credit_settled_usage_trigger_v1();
-- A receipt can settle after the job finished.
DROP TRIGGER IF EXISTS collection_credit_settled_usage_on_receipt ON public.collection_call_receipts;
CREATE TRIGGER collection_credit_settled_usage_on_receipt
 AFTER INSERT OR UPDATE ON public.collection_call_receipts
 FOR EACH ROW EXECUTE FUNCTION public.collection_credit_settled_usage_trigger_v1();

-- A standing Deepline call becomes payable once its signed vault dispatch exists.
DROP TRIGGER IF EXISTS collection_credit_settled_usage_on_dispatch ON public.collection_vault_dispatches;
CREATE TRIGGER collection_credit_settled_usage_on_dispatch
 AFTER INSERT OR UPDATE ON public.collection_vault_dispatches
 FOR EACH ROW EXECUTE FUNCTION public.collection_credit_settled_usage_trigger_v1();

-- Retry credits a trigger deferred (signing in progress, capacity, an error).
CREATE OR REPLACE FUNCTION public.collection_credit_settled_usage_sweep_v1(p_limit integer DEFAULT 50)
RETURNS jsonb LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path=pg_catalog AS $fn$
DECLARE job uuid; jobs integer:=0; calls integer:=0;
BEGIN
 IF p_limit IS NULL OR p_limit NOT BETWEEN 1 AND 500 THEN RAISE EXCEPTION 'invalid sweep limit'; END IF;
 FOR job IN
  SELECT j.job_id FROM public.collection_jobs j
  JOIN public.collection_governed_jobs g ON g.job_id=j.job_id AND g.finished_epoch IS NOT NULL
  WHERE j.mode='live' AND j.status IN ('failed','rejected') AND j.batch_id ~ '^pool-[0-9a-f]{64}$'
    AND j.finished_at>=greatest((SELECT x.cutover_at FROM public.collection_settled_usage_cutover x),
                                clock_timestamp()-interval '7 days')
    AND NOT EXISTS(SELECT FROM public.collection_interrupted_reimbursements i WHERE i.job_id=j.job_id)
    AND EXISTS(SELECT FROM public.collection_calls c
               JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
               WHERE c.job_id=j.job_id AND c.key_id IN (j.openrouter_key_id,j.deepline_key_id)
                 AND r.cost_microusd>0 AND r.cost_microusd<=c.reserved_microusd
                 AND r.provider_id ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$'
                 AND NOT EXISTS(SELECT FROM public.collection_call_receipts other
                                WHERE other.provider_id=r.provider_id
                                  AND (other.job_id,other.request_id)<>(r.job_id,r.request_id))
                 AND (c.provider<>'deepline' OR EXISTS(SELECT FROM public.collection_vault_dispatches d
                                WHERE (d.job_id,d.request_id)=(c.job_id,c.request_id)))
                 AND NOT EXISTS(SELECT FROM public.collection_settled_usage_credits s
                                WHERE (s.job_id,s.request_id)=(c.job_id,c.request_id)))
  ORDER BY j.finished_at DESC
  LIMIT p_limit
 LOOP
  BEGIN
   calls:=calls+public.collection_credit_settled_usage_v1(job); jobs:=jobs+1;
  EXCEPTION WHEN OTHERS THEN
   RAISE WARNING 'settled usage sweep skipped job %: %',job,SQLSTATE;
  END;
 END LOOP;
 RETURN jsonb_build_object('jobs',jobs,'credited_calls',calls);
END $fn$;
ALTER FUNCTION public.collection_credit_settled_usage_sweep_v1(integer) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_credit_settled_usage_sweep_v1(integer)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_credit_settled_usage_sweep_v1(integer) TO lab_arena_service;

-- A credited job can never also be paid as accepted. This retires the owner-run
-- verified finalization (785, last used 2026-11-29) for jobs with settled usage:
-- their usage is paid here instead.
DO $funding$
DECLARE
 fn regprocedure:='public.collection_verify_funding_v1()'::regprocedure;
 body text; attrs jsonb;
 marker constant text := ') THEN RAISE EXCEPTION ''missing verified collection funding''; END IF;';
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,'collection_settled_usage_credits')=0 THEN
  IF cardinality(string_to_array(body,marker))<>2 THEN
   RAISE EXCEPTION 'unexpected collection funding guard';
  END IF;
  body:=replace(body,marker,
   ' OR EXISTS(SELECT FROM public.collection_settled_usage_credits s WHERE s.job_id=NEW.job_id)'||marker);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'collection funding guard authority changed'; END IF;
 END IF;
END $funding$;

-- The owner-run interruption reimbursement never pays a job this ledger credited.
DO $interruptions$
DECLARE
 fn regprocedure:='public.collection_reimburse_verified_interruption_v1(jsonb,boolean)'::regprocedure;
 body text; attrs jsonb; args text;
 marker constant text := 'WHERE r.job_id=j.job_id AND r.interruption_sha256<>proof) THEN';
BEGIN
 -- proargdefaults embeds parse positions; compare the arguments as text instead.
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc'-'proargdefaults',pg_get_function_arguments(p.oid)
  INTO STRICT body,attrs,args
 FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF strpos(body,'collection_settled_usage_credits')=0 THEN
  IF cardinality(string_to_array(body,marker))<>2 THEN
   RAISE EXCEPTION 'unexpected interruption reimbursement';
  END IF;
  body:=replace(body,marker,replace(marker,') THEN',
   ') OR EXISTS(SELECT FROM public.collection_settled_usage_credits s WHERE s.job_id=j.job_id) THEN'));
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc'-'proargdefaults' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
     OR pg_get_function_arguments(fn) IS DISTINCT FROM args
  THEN RAISE EXCEPTION 'interruption reimbursement authority changed'; END IF;
 END IF;
END $interruptions$;

-- Liability counts a credit once, in its source epoch. A credited call leaves
-- the job's spend from that epoch on; earlier (signed) epochs are unchanged.
DO $liability$
DECLARE
 fn regprocedure:='public.collection_epoch_liability_v1(bigint)'::regprocedure;
 body text; attrs jsonb;
 spend constant text := 'WHERE j.status<>''accepted'' AND c.job_id=x.id AND c.key_id IS NOT NULL) b ON true';
 total constant text := 'coalesce(sum(CASE';
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole
  AND p.prosecdef AND p.provolatile='s';
 IF strpos(body,'collection_settled_usage_credits')=0 THEN
  IF cardinality(string_to_array(body,spend))<>2 OR cardinality(string_to_array(body,total))<>2 THEN
   RAISE EXCEPTION 'unexpected standing liability source';
  END IF;
  body:=replace(body,spend,replace(spend,') b ON true',
   ' AND NOT EXISTS(SELECT FROM public.collection_settled_usage_credits s WHERE (s.job_id,s.request_id)=(c.job_id,c.request_id) AND s.source_epoch<=p_epoch)) b ON true'));
  body:=replace(body,total,
   '(SELECT coalesce(sum(s.reward_microusd),0) FROM public.collection_settled_usage_credits s WHERE s.source_epoch=p_epoch)::bigint + '||total);
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'standing liability authority changed'; END IF;
 END IF;
END $liability$;

-- Quote each credited job once per payee. The row kind keeps the digest
-- distinct; the accepted, interrupted, forfeit and logging rules are unchanged.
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
  UNION ALL
  SELECT s.job_id,s.miner_hotkey,sum(s.reward_microusd),NULL::text,
         'settled_usage'::text kind,
         concat_ws('|','settled_usage',s.job_id,s.miner_hotkey,sum(s.reward_microusd),sum(s.cost_microusd)) digest_line
  FROM public.collection_settled_usage_credits s
  JOIN public.collection_jobs j USING(job_id)
  WHERE s.source_epoch=p_epoch-1 AND j.status IN ('failed','rejected') AND j.mode='live'
    AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x
                   WHERE x.job_id=s.job_id AND x.miner_hotkey=s.miner_hotkey)
    AND public.collection_reimbursement_payable_v1(s.source_epoch,s.miner_hotkey)
  GROUP BY s.job_id,s.miner_hotkey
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
GRANT EXECUTE ON FUNCTION public.collection_reward_quotes_v1(bigint) TO lab_arena_service;

DO $restore_acl$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.settled_usage_schema_acl) THEN
  REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
    IS DISTINCT FROM (SELECT nspacl FROM pg_temp.settled_usage_schema_acl) THEN
  RAISE EXCEPTION 'schema authority changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
