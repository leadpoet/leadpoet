-- Stop new SN71 base jobs at a spending limit. All amounts are SN71 subnet emissions.
--
-- Rule (approved 2026-12-20): base jobs may use at most 87% of each epoch's funding
-- limit, and at most $650 in a UTC day. Both limits live in collection_base_spend_v1().
--
-- Base means a live pool batch that is neither an evaluation nor research.
-- Day: the UTC date the job was claimed (collection_day). It never changes, so a job
--   that crosses midnight stays on the day it was claimed.
-- Epoch: a finished job belongs to the epoch it settled in (accepted_epoch, or the
--   newest valued epoch when it failed). A running job counts in the current epoch,
--   whenever it was claimed, so an epoch change carries its reservation forward.
-- Running jobs are read live at their maximum emissions. The trigger moves a job to the
--   tally in the same transaction that ends its run, so it is never counted twice.
-- A failed job is charged once, when it ends, for each call's cost, or for the full
--   reservation while the cost is unknown. Later receipts and credits only lower that.
--
-- Evaluation, research and jobs already running are unchanged. No existing row changes.
-- To revert, use 1035-stop-base-jobs-at-spend-limit-rollback.sql.template.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE base_spend_1035_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Emissions of finished base jobs. Derived data: it can be rebuilt from collection_jobs.
-- A second run stops here, because the table already exists.
CREATE TABLE public.collection_base_spend (
 collection_day date NOT NULL,
 epoch bigint NOT NULL,
 settled_microusd bigint NOT NULL CHECK(settled_microusd>=0),
 PRIMARY KEY(collection_day,epoch)
) WITH (fillfactor=50);
CREATE INDEX collection_base_spend_epoch ON public.collection_base_spend(epoch);
ALTER TABLE public.collection_base_spend OWNER TO lab_arena_owner;
ALTER TABLE public.collection_base_spend ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_base_spend FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- Every claim reads the running jobs through this index. Production has had it since 851.
CREATE INDEX IF NOT EXISTS collection_live_active_liability_ids ON public.collection_jobs(job_id)
 WHERE mode='live' AND status IN ('running','ready');

-- The two helpers have no SET clause so that their callers, which pin it, can inline them.
CREATE FUNCTION public.collection_is_base_batch_v1(p_batch text) RETURNS boolean
LANGUAGE sql STABLE AS $fn$
 SELECT p_batch ~ '^pool-[0-9a-f]{64}$'
  AND p_batch<>'pool-e1230b4a3b15ef6dbf9646881e33235e67ed1b9161f7d46541c4609034b3183d' -- ICP comparison
  AND NOT EXISTS(SELECT FROM public.collection_evaluation_rosters e WHERE e.batch_id=p_batch)
  AND NOT EXISTS(SELECT FROM public.collection_batches b WHERE b.batch_id=p_batch AND b.experiment_terms_hash IN (
   'sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d',
   'sha256:03affa61e1a90eff54772813c20f1d0d18e20f642de9f2fd907a0b7ce3ba4198'))
$fn$;

-- What a finished job can cost, by the same rules as collection_epoch_liability_v1().
CREATE FUNCTION public.collection_finished_emissions_v1(p_job uuid,p_status text,p_price bigint,p_rate integer)
RETURNS bigint LANGUAGE sql STABLE AS $fn$
 SELECT CASE WHEN p_status='accepted' THEN p_price ELSE (
  SELECT ceil(coalesce(sum(coalesce(r.cost_microusd,c.reserved_microusd)),0)*coalesce(p_rate,12500)::numeric/10000)::bigint
  FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
  WHERE c.job_id=p_job AND c.key_id IS NOT NULL) END
$fn$;

CREATE FUNCTION public.collection_count_base_spend_v1() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $fn$
DECLARE amount bigint;
BEGIN
 IF NOT public.collection_is_base_batch_v1(NEW.batch_id) THEN RETURN NULL; END IF;
 amount:=public.collection_finished_emissions_v1(NEW.job_id,NEW.status,NEW.price_microusd,NEW.reward_rate_bps);
 IF amount=0 THEN RETURN NULL; END IF;
 INSERT INTO public.collection_base_spend AS t(collection_day,epoch,settled_microusd)
 VALUES(NEW.collection_day,coalesce(NEW.accepted_epoch,(SELECT max(c.epoch) FROM public.collection_epoch_capacity c),0),amount)
 ON CONFLICT(collection_day,epoch) DO UPDATE SET settled_microusd=t.settled_microusd+excluded.settled_microusd;
 RETURN NULL;
END $fn$;

-- Creating the trigger blocks job writes until commit, so the first fill misses nothing.
CREATE TRIGGER collection_count_base_spend
 AFTER UPDATE OF status ON public.collection_jobs
 FOR EACH ROW WHEN (NEW.mode='live' AND NEW.status IS DISTINCT FROM OLD.status AND NEW.status NOT IN ('running','ready'))
 EXECUTE FUNCTION public.collection_count_base_spend_v1();

INSERT INTO public.collection_base_spend(collection_day,epoch,settled_microusd)
SELECT collection_day,epoch,sum(amount)::bigint FROM (
 SELECT j.collection_day,coalesce(j.accepted_epoch,g.finished_epoch,g.budget_epoch,0) AS epoch,
        public.collection_finished_emissions_v1(j.job_id,j.status,j.price_microusd,j.reward_rate_bps) AS amount
 FROM public.collection_jobs j LEFT JOIN public.collection_governed_jobs g USING(job_id)
 WHERE j.mode='live' AND j.status NOT IN ('running','ready')
   AND j.collection_day>=(clock_timestamp() AT TIME ZONE 'UTC')::date-1
   AND j.batch_id IN (SELECT b.batch_id FROM public.collection_batches b WHERE public.collection_is_base_batch_v1(b.batch_id))
) finished WHERE amount>0 GROUP BY 1,2;

-- Base spend now, both limits, and whether base is stopped. Read only.
-- p_next_microusd is the most the next job can cost. The default is today's base job:
-- a 45,000 micro-USD budget at the 1.50 top rate the claim already plans with.
-- Anything missing or stale gives no room, so base stops.
CREATE FUNCTION public.collection_base_spend_v1(p_next_microusd bigint DEFAULT 67500) RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $fn$
 WITH limits AS (
  SELECT 650000000::bigint AS day_limit, 8700 AS epoch_share_bps
 ), clock AS (
  SELECT (clock_timestamp() AT TIME ZONE 'UTC')::date AS today,(SELECT max(epoch) FROM public.collection_epoch_capacity) AS epoch
 ), in_flight AS (
  SELECT count(*) AS jobs,coalesce(sum(m.most),0)::bigint AS epoch_amount,
         coalesce(sum(m.most) FILTER (WHERE j.collection_day=(SELECT today FROM clock)),0)::bigint AS day_amount
  FROM public.collection_jobs j CROSS JOIN LATERAL (
   SELECT greatest(j.price_microusd,ceil(j.budget_microusd*coalesce(j.reward_rate_bps,15000)::numeric/10000)) AS most) m
  WHERE j.mode='live' AND j.status IN ('running','ready') AND public.collection_is_base_batch_v1(j.batch_id)
 ), spend AS (
  SELECT c.today,c.epoch,l.day_limit,f.jobs,f.day_amount,f.epoch_amount,
   (SELECT trunc(v.target_limit_microusd::numeric*l.epoch_share_bps/10000)::bigint FROM public.collection_epoch_capacity v
     WHERE v.epoch=c.epoch AND v.validated_at>clock_timestamp()-interval '5 minutes') AS epoch_limit,
   f.day_amount+coalesce((SELECT sum(t.settled_microusd) FROM public.collection_base_spend t WHERE t.collection_day=c.today),0)::bigint AS day_spend,
   f.epoch_amount+coalesce((SELECT sum(t.settled_microusd) FROM public.collection_base_spend t WHERE t.epoch=c.epoch),0)::bigint AS epoch_spend,
   EXISTS(SELECT FROM pg_trigger g WHERE g.tgrelid='public.collection_jobs'::regclass
           AND g.tgname='collection_count_base_spend' AND g.tgenabled IN ('O','A')) AS counting
  FROM limits l CROSS JOIN clock c CROSS JOIN in_flight f
 ), answer AS (
  SELECT s.*,CASE WHEN s.counting AND s.epoch_limit IS NOT NULL
   THEN least(s.day_limit-s.day_spend,s.epoch_limit-s.epoch_spend) END AS room FROM spend s
 )
 SELECT jsonb_build_object('utc_day',today,'epoch',epoch,
  'day_spend_microusd',day_spend,'day_limit_microusd',day_limit,
  'epoch_spend_microusd',epoch_spend,'epoch_limit_microusd',epoch_limit,
  'in_flight_jobs',jobs,'in_flight_day_microusd',day_amount,'in_flight_epoch_microusd',epoch_amount,
  'room_microusd',room,'stopped',coalesce(room<p_next_microusd,true))
 FROM answer
$fn$;

DO $owners$
DECLARE f regprocedure;
BEGIN
 FOREACH f IN ARRAY ARRAY['public.collection_is_base_batch_v1(text)'::regprocedure,
   'public.collection_finished_emissions_v1(uuid,text,bigint,integer)'::regprocedure,
   'public.collection_count_base_spend_v1()'::regprocedure,'public.collection_base_spend_v1(bigint)'::regprocedure] LOOP
  EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',f);
  EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC,anon,authenticated,service_role,lab_arena_service',f);
 END LOOP;
END $owners$;
GRANT EXECUTE ON FUNCTION public.collection_base_spend_v1(bigint) TO lab_arena_service;

-- One check in the claim, after its locks and before any funding work. Claims that insert a
-- job are serialised until commit by those locks, so two claims cannot use the same room.
-- It reserves the largest budget in the batch. Base batches have no per-slot budget override.
DO $claim$
DECLARE
 f constant regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 anchor constant text:='     IF open_lanes>=tier_count THEN RETURN NULL; END IF;';
 gate constant text:=$gate$
     -- Base jobs stop at their own spending limit (1035). Evaluation and research do not.
     IF NOT coalesce(icp_wave OR ranked_wave OR research_pool,false) AND (public.collection_base_spend_v1((
       SELECT CASE WHEN count(*)=count(p_budgets->>m.id) THEN ceil(max((p_budgets->>m.id)::numeric)*public.collection_standing_max_rate_bps_v1()/10000)::bigint END
       FROM jsonb_array_elements_text(p_models) m(id)))->>'stopped')::boolean IS DISTINCT FROM false
     THEN RETURN NULL; END IF;$gate$;
 body text; attrs jsonb; required text;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
  WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='v';
 -- The check is only right if these parts of the live claim are the ones it was written for.
 FOREACH required IN ARRAY ARRAY[anchor,'icp_wave boolean := p_batch=','ranked_wave boolean := p_batch IN (',
   'research_pool boolean := pooled AND p_terms_hash IN (''sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d'',''sha256:03affa61e1a90eff54772813c20f1d0d18e20f642de9f2fd907a0b7ce3ba4198'');',
   'shared_model_preview:=established_admission AND p_expected_model IS NULL;','collection_standing_funded_writer:finney:71'] LOOP
  IF cardinality(string_to_array(body,required))<>2 THEN RAISE EXCEPTION 'unexpected governed claim near: %',left(required,60); END IF;
 END LOOP;
 IF strpos(body,'collection_base_spend')>0 THEN RAISE EXCEPTION 'governed claim already has a base spend check'; END IF;
 EXECUTE replace(body,anchor,anchor||gate);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'governed claim authority changed'; END IF;
END $claim$;

DO $restore_acl$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.base_spend_1035_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.base_spend_1035_acl)
 THEN RAISE EXCEPTION 'public schema privileges changed'; END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
