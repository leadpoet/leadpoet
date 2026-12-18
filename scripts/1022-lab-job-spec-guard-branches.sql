-- Generic job lane, phase 3: the one-time guard change (design "SN71 generic job lane", approval 1).
--
-- Authority: Gavin, SUBNET desk, December 18 2026, "Approve all six". Item 1 approves spec branches in the
-- key-scope CHECK, the governed claim, the generator bill, the reward job guard, the evaluation request
-- reservation, the vault dispatch reservation, the evaluation job guard and the 758 standing-funded job
-- trigger, with pay unchanged at 1.30x. Item 2: $100 of subnet emissions per spec and $500 a day, enforced at
-- register (1020) and at claim (here). Item 3: at most 3 leases per slot.
--
-- Shape. Every existing guard keeps its text: each patch below inserts one spec branch at one marker, and
-- removing the inserted text restores the function byte for byte (the tests check exactly that). A branch
-- runs only when the batch is a registered evaluation spec whose batch row carries the spec's own marker
-- commit (its batch hash prefix; public.lab_job_spec_batch_v1). No named batch can be one: named batches
-- carry a real harness commit, and lab_job_spec_publish_v1 refuses a batch id that already exists with other
-- content, so registering an evaluation spec over a named batch id fails. A training_generation spec is never
-- a spec batch here. The named-batch lists, collection_evaluation_release_v1, collection_held_evaluation_draws_v1,
-- collection_reward_quotes_v1, collection_pool_reward_rate_bps_v1, collection_pool_target_v1, the 867 read
-- models, 907, settlement, distributions and weights are not touched.
--
-- Pay. A spec job's reward rate is set to 13000 bps at insert (the published multiplier, as for every
-- ranked roster) and both CHECKs below require exactly 13000. Acceptance uses the named-batch rule unchanged
-- (verified_actual_cost_v1: 1 to 64 eval-N calls, every one with a vault receipt, and a verified bill), so
-- collection_pool_target_v1 pays verified cost x 1.30.
--
-- Caps on actual spend. Spend here is the reward target in subnet emissions: cost x 13000 / 10000. A job's
-- exposure is its full budget while it runs, and afterwards the sum of each call's settled cost or, until
-- settled, its reservation. A claim is refused unless (spec exposure + this draw) in emissions is within
-- least(the spec's max_spend_microusd, the per-spec cap), and (all spec jobs drawn this UTC day + this
-- draw) within the daily cap. The claim lock serializes these sums. Every call reservation re-checks them,
-- so a late bill above its reservation stops further calls. Caps are read from lab_job_spec_caps (1020),
-- which only a migration can append to.
--
-- Funding consent. Spec jobs draw only on grants whose signed terms and task scope are listed for the
-- spec's purpose in lab_job_spec_consent_terms. This migration lists none, so no spec can be claimed until
-- a reviewed migration adds the new opt-in scope (approval 4). Path T (training_generation) specs are never
-- claimed here: Path T waits for approval 6.
--
-- Re-lease. A failed slot is leased again (attempt 2 or 3, up to the spec's max_leases_per_slot) only when
-- no call of any earlier attempt was charged or unclear: each has a receipt with no cost and either HTTP
-- 429 or a non-2xx status with no generation id. A charged or unclear failure is never sent again.
--
-- Requires 1020. Idempotent: a second run changes nothing.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='120s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('lab-job-spec-register',0));

CREATE TEMP TABLE spec1022_acl ON COMMIT DROP AS SELECT nspacl,
  has_schema_privilege('lab_arena_owner','public','CREATE') had_create FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $requires1022$
BEGIN
 IF to_regclass('public.lab_job_specs') IS NULL OR to_regclass('public.lab_job_spec_caps') IS NULL
    OR to_regprocedure('public.lab_job_spec_register_v1(jsonb,jsonb)') IS NULL
 THEN RAISE EXCEPTION 'migration 1022 requires migration 1020'; END IF;
END $requires1022$;

-- Grants a spec may draw on: the latest row per (terms, scope, purpose) decides. Written only by migration.
CREATE TABLE IF NOT EXISTS public.lab_job_spec_consent_terms (
 consent_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 terms_sha256 text NOT NULL CHECK(terms_sha256 ~ '^sha256:[0-9a-f]{64}$'),
 task_scope text NOT NULL CHECK(task_scope ~ '^[a-z][a-z0-9_]{0,63}$'),
 purpose text NOT NULL CHECK(purpose IN ('evaluation','training_generation')),
 accepted boolean NOT NULL,
 migration text NOT NULL CHECK(migration ~ '^[0-9]{3,5}$'),
 set_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
ALTER TABLE public.lab_job_spec_consent_terms OWNER TO lab_arena_owner;
ALTER TABLE public.lab_job_spec_consent_terms ENABLE ROW LEVEL SECURITY;
DO $consent_triggers1022$
BEGIN
 IF NOT EXISTS(SELECT FROM pg_trigger WHERE tgrelid='public.lab_job_spec_consent_terms'::regclass
               AND tgname='lab_job_spec_consent_terms_append_only') THEN
  CREATE TRIGGER lab_job_spec_consent_terms_append_only BEFORE UPDATE OR DELETE ON public.lab_job_spec_consent_terms
   FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();
  CREATE TRIGGER lab_job_spec_consent_terms_no_truncate BEFORE TRUNCATE ON public.lab_job_spec_consent_terms
   FOR EACH STATEMENT EXECUTE FUNCTION public.lab_arena_append_only_v1();
  -- The same tripwire as the caps table: an owner insert must name the migration that writes it.
  CREATE TRIGGER lab_job_spec_consent_terms_migration_only BEFORE INSERT ON public.lab_job_spec_consent_terms
   FOR EACH ROW EXECUTE FUNCTION public.lab_job_spec_cap_insert_guard_v1();
 END IF;
END $consent_triggers1022$;

CREATE OR REPLACE FUNCTION public.lab_job_spec_batch_v1(p_batch text) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $batch1022$
 SELECT p_batch ~ '^pool-[0-9a-f]{64}$'
  AND EXISTS(SELECT FROM public.lab_job_specs s WHERE s.batch_id=p_batch AND s.purpose='evaluation')
  AND EXISTS(SELECT FROM public.collection_batches b WHERE b.batch_id=p_batch AND b.harness_commit=substr(p_batch,6,40))
$batch1022$;

CREATE OR REPLACE FUNCTION public.lab_job_spec_consent_v1(p_batch text,p_consent jsonb) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $consent1022$
 SELECT coalesce((
  SELECT t.accepted FROM public.lab_job_specs s JOIN public.lab_job_spec_consent_terms t ON t.purpose=s.purpose
  WHERE s.batch_id=p_batch AND t.terms_sha256=p_consent#>>'{body,terms_sha256}'
    AND t.task_scope=p_consent#>>'{body,task_scope}'
  ORDER BY t.consent_id DESC LIMIT 1),false)
$consent1022$;

-- Cost exposure of spec jobs: one spec (p_batch) or every spec job drawn on one UTC day (p_day).
CREATE OR REPLACE FUNCTION public.lab_job_spec_exposure_v1(p_batch text,p_day date) RETURNS bigint
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $exposure1022$
 SELECT coalesce(sum(CASE WHEN j.status IN ('running','ready') THEN greatest(j.budget_microusd,u.used) ELSE u.used END),0)::bigint
 FROM public.collection_jobs j JOIN public.lab_job_specs s ON s.batch_id=j.batch_id AND s.purpose='evaluation'
 CROSS JOIN LATERAL (
  SELECT coalesce(sum(coalesce(r.cost_microusd,c.reserved_microusd)),0)::bigint used
  FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
  WHERE c.job_id=j.job_id) u
 WHERE j.mode='live' AND j.harness_commit=substr(j.batch_id,6,40) AND (p_batch IS NULL OR j.batch_id=p_batch) AND (p_day IS NULL OR j.collection_day=p_day)
   AND (p_batch IS NOT NULL OR p_day IS NOT NULL)
$exposure1022$;

-- True when (current exposure + p_draw) stays within the spec's caps and the day's cap, in subnet emissions.
CREATE OR REPLACE FUNCTION public.lab_job_spec_room_v1(p_batch text,p_day date,p_draw bigint) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $room1022$
 SELECT coalesce(
  (public.lab_job_spec_exposure_v1(s.batch_id,NULL)+p_draw)::numeric*13000
     <= least(s.max_spend_microusd,public.lab_job_spec_cap_v1('per_spec'))::numeric*10000
  AND (public.lab_job_spec_exposure_v1(NULL,p_day)+p_draw)::numeric*13000
     <= public.lab_job_spec_cap_v1('daily')::numeric*10000,false)
 FROM public.lab_job_specs s WHERE s.batch_id=p_batch AND p_day IS NOT NULL AND p_draw>=0
$room1022$;

CREATE OR REPLACE FUNCTION public.lab_job_spec_enabled_v1(p_batch text) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $enabled1022$
 SELECT coalesce((SELECT s.purpose='evaluation' AND s.expires_at>clock_timestamp()
   AND NOT EXISTS(SELECT FROM public.lab_job_spec_events v WHERE v.spec_sha256=s.spec_sha256 AND v.event='disabled')
  FROM public.lab_job_specs s WHERE s.batch_id=p_batch),false)
$enabled1022$;

CREATE OR REPLACE FUNCTION public.lab_job_spec_max_leases_v1(p_batch text) RETURNS integer
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $leases1022$
 SELECT CASE WHEN s.document#>>'{failure_policy,max_leases_per_slot}' ~ '^[1-3]$'
             THEN (s.document#>>'{failure_policy,max_leases_per_slot}')::integer ELSE 1 END
 FROM public.lab_job_specs s WHERE s.batch_id=p_batch
$leases1022$;

-- A spec's canary is complete when every canary slot it has (0 and 1) holds one accepted, verified job.
-- Unlike collection_evaluation_canary_complete_v1 this tolerates the failed earlier attempts of a re-lease.
CREATE OR REPLACE FUNCTION public.lab_job_spec_canary_complete_v1(p_batch text) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $canary1022$
 SELECT EXISTS(SELECT FROM public.lab_job_specs WHERE batch_id=p_batch) AND NOT EXISTS(
  SELECT FROM public.lab_job_specs s JOIN public.lab_job_spec_slots sl ON sl.spec_sha256=s.spec_sha256
  WHERE s.batch_id=p_batch AND sl.slot IN (0,1) AND NOT EXISTS(
   SELECT FROM public.collection_jobs j WHERE j.batch_id=p_batch AND j.slot=sl.slot AND j.status='accepted'
    AND j.artifact_sha256 IS NOT NULL AND j.model=sl.model
    AND j.quality IS NOT DISTINCT FROM '{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
    AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL))
$canary1022$;

-- No call of this job was charged or is unclear, so its slot may be leased again. A receipt's NULL cost
-- counts as zero; a call with no receipt at all is unclear.
CREATE OR REPLACE FUNCTION public.lab_job_spec_uncharged_v1(p_job uuid) RETURNS boolean
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $uncharged1022$
DECLARE credited boolean:=false;
BEGIN
 IF EXISTS(
   SELECT FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
   WHERE c.job_id=p_job AND NOT coalesce(r.job_id IS NOT NULL AND coalesce(r.cost_microusd,0)=0
     AND (r.http_status=429 OR (r.http_status NOT BETWEEN 200 AND 299 AND r.provider_id IS NULL)),false))
 THEN RETURN false; END IF;
 -- 907's settled-usage credits pay a failed job's usage; a credited job was charged. Read dynamically so the
 -- check also holds on a database built without 907.
 IF to_regclass('public.collection_settled_usage_credits') IS NOT NULL THEN
  EXECUTE 'SELECT EXISTS(SELECT FROM public.collection_settled_usage_credits u WHERE u.job_id=$1)' INTO credited USING p_job;
 END IF;
 RETURN NOT credited;
END $uncharged1022$;

-- 773's route back-off with 879's adaptive admission, as collection_governed_claim_v1 applies it (its
-- held_routes CTE), for one (model, route).
CREATE OR REPLACE FUNCTION public.lab_job_spec_route_held_v1(p_model text,p_route text,p_epoch bigint,p_tier integer)
RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $held1022$
 SELECT EXISTS(SELECT FROM public.collection_route_backoff h
  WHERE h.model=p_model AND h.route=p_route AND h.unavailable_until>clock_timestamp()-interval '15 minutes'
  AND CASE WHEN h.unavailable_until>clock_timestamp() THEN true
           ELSE (SELECT count(*) FROM public.collection_jobs current_job
                 JOIN public.collection_governed_jobs a USING(job_id)
                 WHERE current_job.mode='live' AND current_job.status='running' AND a.model=h.model AND a.route=h.route
                   AND (NOT EXISTS (SELECT FROM public.collection_keys k
                                    WHERE k.key_id=current_job.openrouter_key_id AND k.revoked_at IS NOT NULL)
                        OR EXISTS (SELECT FROM public.collection_calls c
                                   WHERE c.job_id=current_job.job_id)))
              > (SELECT count(*) FROM (
                   SELECT FROM public.collection_jobs finished JOIN public.collection_governed_jobs a USING(job_id)
                   WHERE finished.mode='live' AND finished.status='accepted' AND finished.price_microusd>0
                     AND finished.accepted_epoch BETWEEN p_epoch-1 AND p_epoch
                     AND finished.created_at>=h.unavailable_until AND a.model=h.model AND a.route=h.route
                   LIMIT p_tier * 8
                 ) proven) / CASE WHEN h.delay_seconds>=240 THEN 8 WHEN h.delay_seconds>=120 THEN 4 WHEN h.delay_seconds>=60 THEN 2 ELSE 1 END
      END)
$held1022$;

-- Writes the batch and roster rows a registered evaluation spec needs, the way roster migrations do
-- (1016): one route and one slot cap per model, canary slots {0,1}, 64 requests. Refuses a batch id that
-- already exists with other content, so no named batch can become a spec.
CREATE OR REPLACE FUNCTION public.lab_job_spec_publish_v1(p_spec text) RETURNS void
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $publish1022$
DECLARE s public.lab_job_specs; routes jsonb; caps jsonb; prices jsonb; scenarios jsonb; models jsonb;
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
BEGIN
 SELECT * INTO STRICT s FROM public.lab_job_specs WHERE spec_sha256=p_spec;
 IF s.purpose<>'evaluation' THEN RETURN; END IF;
 IF s.slot_count>4096 OR (SELECT count(*) FROM public.lab_job_spec_slots WHERE spec_sha256=p_spec)<>s.slot_count
 THEN RAISE EXCEPTION 'lab_job_spec_roster_too_large'; END IF;
 IF EXISTS(SELECT FROM public.lab_job_spec_slots WHERE spec_sha256=p_spec GROUP BY model
           HAVING count(DISTINCT route)>1 OR count(DISTINCT draw_cap_microusd)>1 OR bool_or(path<>'E'))
 THEN RAISE EXCEPTION 'lab_job_spec_roster_ambiguous'; END IF;
 SELECT jsonb_object_agg(model,route),jsonb_object_agg(model,draw_cap_microusd),jsonb_object_agg(model,0)
   INTO routes,caps,prices
   FROM (SELECT DISTINCT model,route,draw_cap_microusd FROM public.lab_job_spec_slots WHERE spec_sha256=p_spec) m;
 SELECT jsonb_agg('spec-'||substr(case_sha256,8) ORDER BY slot),jsonb_agg(model ORDER BY slot)
   INTO scenarios,models FROM public.lab_job_spec_slots WHERE spec_sha256=p_spec;
 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(s.batch_id,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS(SELECT FROM public.collection_evaluation_rosters e WHERE e.batch_id=s.batch_id
    AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'lab_job_spec_roster_conflict'; END IF;
 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(s.batch_id,'live',substr(s.batch_id,6,40),scenarios,models,prices,caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS(SELECT FROM public.collection_batches b WHERE b.batch_id=s.batch_id
    AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)=
        ('live',substr(s.batch_id,6,40),scenarios,models,prices,caps,terms))
 THEN RAISE EXCEPTION 'lab_job_spec_batch_conflict'; END IF;
END $publish1022$;

-- The 758 branch: the same standing-funded checks as a ranked roster's job, with the grant's consent
-- matched against lab_job_spec_consent_terms instead of the sales_sandbox scope.
CREATE OR REPLACE FUNCTION public.lab_job_spec_check_funding_v1(j public.collection_jobs) RETURNS void
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $funding1022$
BEGIN
 IF j.mode<>'live' OR j.price_microusd<>0 OR j.deepline_key_id IS NOT NULL OR NOT EXISTS(
   SELECT FROM public.collection_batches b JOIN public.collection_registrations r ON r.registration_id=j.registration_id
   JOIN public.collection_keys k ON k.registration_id=r.registration_id AND k.key_id=j.openrouter_key_id
   WHERE b.batch_id=j.batch_id AND b.mode='live' AND b.harness_commit=j.harness_commit
    AND b.scenario_ids->>(j.slot::int)=j.scenario_id AND b.models->>(j.slot::int)=j.model
    AND (b.budgets->>j.model)::bigint=j.budget_microusd AND b.prices->j.model='0'::jsonb
    AND r.mode='live' AND r.miner_hotkey=j.miner_hotkey AND k.provider='openrouter' AND k.miner_hotkey=r.miner_hotkey
    AND public.lab_job_spec_consent_v1(j.batch_id,r.consent)
    AND r.revoked_at IS NULL AND k.revoked_at IS NULL AND public.collection_pool_active_v1()
 ) THEN RAISE EXCEPTION 'invalid standing-funded job'; END IF;
END $funding1022$;

-- A spec job must be one of its spec's registered slots, as frozen in the batch and roster rows.
CREATE OR REPLACE FUNCTION public.lab_job_spec_check_job_v1(j public.collection_jobs) RETURNS void
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $checkjob1022$
DECLARE s public.lab_job_specs; sl public.lab_job_spec_slots; b public.collection_batches;
 e public.collection_evaluation_rosters;
BEGIN
 SELECT * INTO s FROM public.lab_job_specs WHERE batch_id=j.batch_id;
 IF NOT FOUND THEN RAISE EXCEPTION 'spec job outside a registered spec'; END IF;
 SELECT * INTO sl FROM public.lab_job_spec_slots WHERE spec_sha256=s.spec_sha256 AND slot=j.slot;
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=j.batch_id;
 SELECT * INTO e FROM public.collection_evaluation_rosters WHERE batch_id=j.batch_id;
 IF sl.spec_sha256 IS NULL OR b.batch_id IS NULL OR e.batch_id IS NULL OR s.purpose<>'evaluation'
    OR j.mode IS DISTINCT FROM 'live' OR j.deepline_key_id IS NOT NULL
    OR j.model IS DISTINCT FROM sl.model OR j.budget_microusd IS DISTINCT FROM sl.draw_cap_microusd
    OR j.scenario_id IS DISTINCT FROM 'spec-'||substr(sl.case_sha256,8)
    OR j.harness_commit IS DISTINCT FROM substr(j.batch_id,6,40)
    OR b.models->>(j.slot::integer) IS DISTINCT FROM j.model
    OR b.scenario_ids->>(j.slot::integer) IS DISTINCT FROM j.scenario_id
    OR e.slot_caps->>j.model IS DISTINCT FROM j.budget_microusd::text
    OR e.route_map->>j.model IS DISTINCT FROM sl.route
    OR j.attempt IS NULL OR j.attempt<1 OR j.attempt>public.lab_job_spec_max_leases_v1(j.batch_id)
    OR j.reward_rate_bps IS DISTINCT FROM 13000
 THEN RAISE EXCEPTION 'spec job differs from its registered slot'; END IF;
 IF j.slot NOT IN (0,1) AND NOT public.lab_job_spec_canary_complete_v1(j.batch_id) THEN
  RAISE EXCEPTION 'spec canary bills are incomplete';
 END IF;
END $checkjob1022$;

-- Any job that carries a spec's marks (its batch is a spec, its commit is the batch hash prefix, or its
-- scenario is a spec case) must be a registered spec slot. That binds the CHECK branches below to the table.
CREATE OR REPLACE FUNCTION public.lab_job_spec_job_guard_v1() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $guard1022$
BEGIN
 IF NEW.batch_id ~ '^pool-' AND (public.lab_job_spec_batch_v1(NEW.batch_id)
    OR NEW.harness_commit=substr(NEW.batch_id,6,40) OR NEW.scenario_id ~ '^spec-') THEN
  PERFORM public.lab_job_spec_check_job_v1(NEW);
 END IF;
 RETURN NEW;
END $guard1022$;

-- The governed claim's spec branch. Same locks, pause, pool, epoch governor and lane checks as the
-- general path; slots come from the spec, gated by the canary, the slot's lease budget, 773/879 route
-- back-off, the spec's route concurrency and the spec and daily caps on actual spend.
CREATE OR REPLACE FUNCTION public.lab_job_spec_claim_v1(p_job uuid,p_token_hash text,p_batch text,p_mode text,
 p_commit text,p_scenarios jsonb,p_models jsonb,p_prices jsonb,p_budgets jsonb,p_terms_hash text,p_expected_model text,
 p_epoch bigint,p_routes jsonb) RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $claim1022$
DECLARE s public.lab_job_specs; b public.collection_batches; e public.collection_evaluation_rosters;
 job public.collection_jobs; sl public.lab_job_spec_slots; enrollment record; gov_limit bigint; available bigint;
 open_lanes integer; tier_count integer; max_leases integer; attempt_number integer; day_utc date; canary_done boolean;
BEGIN
 PERFORM pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 SELECT * INTO s FROM public.lab_job_specs WHERE batch_id=p_batch;
 IF NOT FOUND THEN RETURN NULL; END IF;
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=p_batch;
 SELECT * INTO e FROM public.collection_evaluation_rosters WHERE batch_id=p_batch;
 IF b.batch_id IS NULL OR e.batch_id IS NULL
    OR (p_mode,p_commit,p_scenarios,p_models,p_prices,p_budgets,p_terms_hash,p_routes) IS DISTINCT FROM
       (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash,e.route_map)
 THEN RETURN jsonb_build_object('error','batch_changed'); END IF;
 SELECT * INTO job FROM public.collection_jobs WHERE job_id=p_job;
 IF FOUND THEN
  IF job.lease_token_hash<>p_token_hash OR job.batch_id<>p_batch OR job.status<>'running' OR job.lease_expires_at<=clock_timestamp()
     OR EXISTS(SELECT FROM public.collection_governed_jobs g WHERE g.job_id=job.job_id AND g.startup_expires_at<=clock_timestamp())
  THEN RETURN jsonb_build_object('error','claim_conflict'); END IF;
  IF p_expected_model IS NULL THEN RETURN jsonb_build_object('model',job.model); END IF;
  IF p_expected_model NOT IN ('*',job.model) THEN RETURN NULL; END IF;
  RETURN (to_jsonb(job)-'lease_token_hash') || jsonb_build_object('owner_coldkey',
   (SELECT owner_coldkey FROM public.collection_registrations WHERE registration_id=job.registration_id));
 END IF;
 IF NOT public.lab_job_spec_enabled_v1(p_batch) OR p_mode IS DISTINCT FROM 'live'
    OR NOT public.collection_pool_active_v1() THEN RETURN NULL; END IF;
 IF NOT EXISTS (SELECT FROM public.lab_arena_restart_claim_control
                WHERE singleton AND NOT operator_paused AND guard_commitment='') THEN RETURN NULL; END IF;
 PERFORM public.collection_expire_worker_leases_v1(false,p_epoch);
 IF current_setting('transaction_isolation')<>'read committed' THEN RAISE EXCEPTION 'pool claims require read committed'; END IF;
 IF p_epoch IS NULL THEN RETURN NULL; END IF;
 SELECT c.target_limit_microusd INTO gov_limit FROM public.collection_epoch_capacity c
  WHERE c.epoch=p_epoch AND c.validated_at>clock_timestamp()-interval '5 minutes'
  AND c.epoch=(SELECT max(epoch) FROM public.collection_epoch_capacity)
  AND NOT EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w WHERE w.network='finney' AND w.netuid=71 AND w.epoch>p_epoch);
 IF NOT FOUND THEN RETURN NULL; END IF;
 SELECT count(*) INTO open_lanes FROM public.collection_jobs WHERE mode='live' AND status='running' AND batch_id LIKE 'pool-%';
 tier_count:=public.collection_worker_lanes_v1();
 IF open_lanes>=tier_count THEN RETURN NULL; END IF;
 available:=trunc(greatest(0,gov_limit-public.collection_epoch_liability_v1(p_epoch))::numeric*10000
                  /public.collection_standing_max_rate_bps_v1())::bigint;
 max_leases:=public.lab_job_spec_max_leases_v1(p_batch);
 day_utc:=(clock_timestamp() AT TIME ZONE 'UTC')::date;
 canary_done:=public.lab_job_spec_canary_complete_v1(p_batch);
 SELECT candidate.* INTO sl FROM public.lab_job_spec_slots candidate
 CROSS JOIN LATERAL (
  SELECT count(*) leases,coalesce(bool_and(prior.status='failed' AND public.lab_job_spec_uncharged_v1(prior.job_id)),true) relet
  FROM public.collection_jobs prior WHERE prior.batch_id=p_batch AND prior.slot=candidate.slot) history
 WHERE candidate.spec_sha256=s.spec_sha256
   AND history.relet AND history.leases<max_leases
   AND (candidate.slot IN (0,1) OR canary_done)
   AND candidate.draw_cap_microusd<=available
   AND NOT public.lab_job_spec_route_held_v1(candidate.model,candidate.route,p_epoch,tier_count)
   AND (CASE WHEN s.document->'route_max_concurrent'->>(candidate.model||'@'||candidate.route) ~ '^[1-9][0-9]{0,3}$'
             THEN (SELECT count(*) FROM public.collection_jobs rj JOIN public.collection_governed_jobs g USING(job_id)
                   WHERE rj.batch_id=p_batch AND rj.status='running' AND g.model=candidate.model AND g.route=candidate.route)
                  < (s.document->'route_max_concurrent'->>(candidate.model||'@'||candidate.route))::integer
             ELSE true END)
 ORDER BY (candidate.model=p_expected_model) DESC NULLS LAST,candidate.slot LIMIT 1;
 IF NOT FOUND THEN RETURN NULL; END IF;
 -- The spec's caps and the day's cap, on actual spend, in subnet emissions.
 IF public.lab_job_spec_room_v1(p_batch,day_utc,sl.draw_cap_microusd) IS NOT TRUE THEN RETURN NULL; END IF;
 SELECT r.registration_id,r.miner_hotkey,o.key_id openrouter_key_id INTO enrollment
 FROM public.collection_registrations r JOIN public.collection_keys o ON o.registration_id=r.registration_id
 LEFT JOIN public.collection_provider_rooms_v1() balance ON balance.key_id=o.key_id
 CROSS JOIN LATERAL (SELECT public.collection_clipped_signed_room_v1(o.key_id,coalesce(balance.provider_room,sl.draw_cap_microusd))
                     AS available OFFSET 0) capacity
 WHERE r.mode='live' AND r.revoked_at IS NULL AND o.revoked_at IS NULL AND o.provider='openrouter'
   AND o.miner_hotkey=r.miner_hotkey AND o.ciphertext_b64 LIKE 'lov1.%'
   AND public.lab_job_spec_consent_v1(p_batch,r.consent)
   AND capacity.available>=sl.draw_cap_microusd
   AND (balance.provider_room IS NULL OR balance.provider_room>=sl.draw_cap_microusd)
   AND NOT EXISTS(SELECT FROM public.collection_calls declined JOIN public.collection_call_receipts rc USING(job_id,request_id)
     WHERE declined.key_id=o.key_id AND declined.provider='openrouter' AND rc.http_status IN (401,402)
       AND declined.created_at>statement_timestamp()-interval '1 hour')
   AND NOT EXISTS(SELECT FROM public.collection_loss_limited_keys_v1(jsonb_build_object(sl.model,sl.route)) limited
                  WHERE limited.key_id=o.key_id)
 ORDER BY (r.consent#>>'{body,priority}')::integer DESC NULLS LAST,
  CASE WHEN balance.provider_room IS NULL THEN 0 ELSE least(capacity.available,balance.provider_room) END DESC,
  r.created_at,r.registration_id
 LIMIT 1 FOR UPDATE OF r,o;
 IF NOT FOUND THEN RETURN NULL; END IF;
 IF p_expected_model IS NULL THEN RETURN jsonb_build_object('model',sl.model); END IF;
 IF p_expected_model NOT IN ('*',sl.model) THEN RETURN NULL; END IF;
 SELECT count(*)+1 INTO attempt_number FROM public.collection_jobs WHERE batch_id=p_batch AND slot=sl.slot;
 INSERT INTO public.collection_jobs(job_id,batch_id,mode,registration_id,miner_hotkey,openrouter_key_id,deepline_key_id,
   slot,attempt,collection_day,scenario_id,model,harness_commit,budget_microusd,price_microusd,lease_token_hash,lease_expires_at)
 VALUES(p_job,p_batch,'live',enrollment.registration_id,enrollment.miner_hotkey,enrollment.openrouter_key_id,NULL,
   sl.slot,attempt_number,day_utc,b.scenario_ids->>sl.slot,sl.model,b.harness_commit,sl.draw_cap_microusd,0,
   p_token_hash,clock_timestamp()+interval '2 hours')
 RETURNING * INTO job;
 INSERT INTO public.collection_governed_jobs(job_id,budget_epoch,model,route,route_map_sha256,tier,concurrent_claims)
 VALUES(job.job_id,p_epoch,sl.model,sl.route,sha256(convert_to(p_routes::text,'UTF8')),tier_count,open_lanes+1);
 RETURN (to_jsonb(job)-'lease_token_hash') || jsonb_build_object('owner_coldkey',
   (SELECT owner_coldkey FROM public.collection_registrations WHERE registration_id=job.registration_id));
END $claim1022$;

-- The evaluation request reservation's spec branch: the named-roster checks against the spec's slot, its
-- max_turns, the spec's canary, the same receipt chain for later turns, and the caps on actual spend.
-- The request hash binds to the reserved call (collection_dispatch_vault_reservation_v1 requires
-- request_hash=p_hash) and the vault signs it into the receipt the bill checks; the gateway rebuilds the
-- wire from (spec, case, history) and refuses a mismatch before it reserves.
CREATE OR REPLACE FUNCTION public.lab_job_spec_consume_request_v1(p_job uuid,p_lease text,p_request text,p_hash text,
 p_envelope_hash text,p_hotkey text,p_model text,p_route text,p_minimum bigint,p_boot uuid,p_batch text,p_scenario text,
 p_previous_transcript_prefix_sha256 text,p_previous_assistant_content_sha256 text) RETURNS jsonb
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $consume1022$
DECLARE s public.lab_job_specs; e public.collection_evaluation_rosters; j public.collection_jobs;
 b public.collection_batches; sl public.lab_job_spec_slots; turn_number integer; max_turns integer;
BEGIN
 IF p_request IS NULL OR p_request !~ '^eval-([0-9]|[1-5][0-9]|6[0-3])$' OR p_batch IS NULL THEN RETURN NULL; END IF;
 turn_number:=substring(p_request from 6)::integer;
 IF NOT public.lab_job_spec_enabled_v1(p_batch) THEN RETURN NULL; END IF;
 SELECT * INTO s FROM public.lab_job_specs WHERE batch_id=p_batch;
 SELECT * INTO e FROM public.collection_evaluation_rosters WHERE batch_id=p_batch;
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=p_batch AND mode='live';
 IF e.batch_id IS NULL OR b.batch_id IS NULL THEN RETURN NULL; END IF;
 SELECT * INTO j FROM public.collection_jobs WHERE job_id=p_job AND batch_id=p_batch
   AND mode='live' AND status='running' AND lease_token_hash=p_lease
   AND miner_hotkey=p_hotkey AND model=p_model AND lease_expires_at>clock_timestamp()
   FOR UPDATE;
 IF NOT FOUND THEN RETURN NULL; END IF;
 SELECT * INTO sl FROM public.lab_job_spec_slots WHERE spec_sha256=s.spec_sha256 AND slot=j.slot;
 IF NOT FOUND OR e.namespace <> 'evaluation' OR e.purpose <> 'evaluation_chat_v1'
    OR sl.model IS DISTINCT FROM p_model OR sl.route IS DISTINCT FROM p_route
    OR e.route_map->>p_model IS DISTINCT FROM p_route
    OR b.models->>(j.slot::integer) IS DISTINCT FROM p_model
    OR b.scenario_ids->>(j.slot::integer) IS DISTINCT FROM j.scenario_id
    OR j.scenario_id IS DISTINCT FROM p_scenario
    OR sl.draw_cap_microusd IS DISTINCT FROM j.budget_microusd
    OR p_minimum IS NULL OR p_minimum < 1 OR p_minimum > j.budget_microusd THEN RETURN NULL; END IF;
 IF j.slot NOT IN (0,1) AND NOT public.lab_job_spec_canary_complete_v1(p_batch) THEN RETURN NULL; END IF;
 max_turns:=CASE WHEN s.document->>'max_turns' ~ '^[1-9][0-9]?$' THEN least(64,(s.document->>'max_turns')::integer) ELSE 1 END;
 IF turn_number >= max_turns THEN RETURN NULL; END IF;
 -- A late bill above its reservation can push exposure past a cap: then no further call is reserved.
 IF public.lab_job_spec_room_v1(p_batch,j.collection_day,0) IS NOT TRUE THEN RETURN NULL; END IF;
 IF turn_number=0 THEN
   IF p_previous_transcript_prefix_sha256 IS NOT NULL OR p_previous_assistant_content_sha256 IS NOT NULL THEN RETURN NULL; END IF;
 ELSIF p_previous_transcript_prefix_sha256 IS NULL OR p_previous_transcript_prefix_sha256 !~ '^sha256:[0-9a-f]{64}$'
    OR p_previous_assistant_content_sha256 IS NULL OR p_previous_assistant_content_sha256 !~ '^sha256:[0-9a-f]{64}$'
    OR NOT EXISTS (
      SELECT FROM public.collection_vault_dispatches d
      JOIN public.collection_calls c USING(job_id,request_id) JOIN public.collection_call_receipts r USING(job_id,request_id)
      WHERE d.job_id=p_job AND d.request_id='eval-'||(turn_number-1)::text
        AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
        AND r.http_status=200 AND r.cost_microusd BETWEEN 1 AND c.reserved_microusd
        AND r.provider_id=d.receipt#>>'{document,generation_id}' AND d.receipt#>>'{document,outcome}'='response'
        AND d.receipt#>>'{document,response_status}'='200' AND d.receipt#>>'{document,request_sha256}'=c.request_hash
        AND d.receipt#>>'{document,transcript_prefix_sha256}'=p_previous_transcript_prefix_sha256
        AND d.receipt#>>'{document,assistant_content_sha256}'=p_previous_assistant_content_sha256
    ) THEN RETURN NULL;
 END IF;
 RETURN public.collection_dispatch_vault_reservation_v1(
   p_job,p_lease,p_request,p_hash,p_envelope_hash,p_hotkey,p_model,p_route,p_minimum,p_boot);
END $consume1022$;

-- The spec branches, one insertion per marker. Removing each replacement's added text restores the body.
CREATE TEMP TABLE spec1022_patches ON COMMIT DROP AS SELECT * FROM (VALUES
 ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,
  $m$
BEGIN
 established_admission:=pooled AND$m$,
  $r$
BEGIN
 IF public.lab_job_spec_batch_v1(p_batch) THEN
  RETURN public.lab_job_spec_claim_v1(p_job,p_token_hash,p_batch,p_mode,p_commit,p_scenarios,p_models,p_prices,p_budgets,p_terms_hash,p_expected_model,p_epoch,p_routes);
 END IF;
 established_admission:=pooled AND$r$),
 ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,
  $m$')) OR j.batch_id !~ '^pool-[a-f0-9]{64}$' OR bool_and(EXISTS ($m$,
  $r$') AND NOT public.lab_job_spec_batch_v1(j.batch_id)) OR j.batch_id !~ '^pool-[a-f0-9]{64}$' OR bool_and(EXISTS ($r$),
 ('public.collection_reward_job_guard_v1()'::regprocedure,
  $m$') THEN
   RAISE EXCEPTION 'evaluation verdict belongs to the frozen ICP roster';$m$,
  $r$') AND NOT public.lab_job_spec_batch_v1(NEW.batch_id) THEN
   RAISE EXCEPTION 'evaluation verdict belongs to the frozen ICP roster';$r$),
 ('public.collection_reward_job_guard_v1()'::regprocedure,
  $m$
 ELSE NEW.quality->>'training_status' IN ('accepted','code_rejected') END,false)$m$,
  $r$
 WHEN public.lab_job_spec_batch_v1(NEW.batch_id) THEN NEW.quality='{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
   AND (SELECT count(*) BETWEEN 1 AND 64 AND bool_and(c.request_id ~ '^eval-([0-9]|[1-5][0-9]|6[0-3])$' AND c.key_id IS NOT NULL)
        FROM public.collection_calls c WHERE c.job_id=NEW.job_id)
   AND public.collection_verified_generator_bill_v1(NEW.job_id) IS NOT NULL
 ELSE NEW.quality->>'training_status' IN ('accepted','code_rejected') END,false)$r$),
 ('public.collection_evaluation_job_guard_v1()'::regprocedure,
  $m$ IF NOT FOUND THEN RETURN NEW; END IF;
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=NEW.batch_id;$m$,
  $r$ IF NOT FOUND THEN RETURN NEW; END IF;
 IF public.lab_job_spec_batch_v1(NEW.batch_id) THEN PERFORM public.lab_job_spec_check_job_v1(NEW); RETURN NEW; END IF;
 SELECT * INTO b FROM public.collection_batches WHERE batch_id=NEW.batch_id;$r$),
 ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,
  $m$ turn_number:=substring(p_request from 6)::integer;
$m$,
  $r$ IF public.lab_job_spec_batch_v1(p_batch) THEN
  RETURN public.lab_job_spec_consume_request_v1(p_job,p_lease,p_request,p_hash,p_envelope_hash,p_hotkey,p_model,p_route,p_minimum,p_boot,p_batch,p_scenario,p_previous_transcript_prefix_sha256,p_previous_assistant_content_sha256);
 END IF;
 turn_number:=substring(p_request from 6)::integer;
$r$),
 ('public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure,
  $m$AND r.consent#>>'{body,task_scope}' IN ('sales_sandbox','live_gtm_research')) THEN RETURN NULL; END IF;$m$,
  $r$AND CASE WHEN public.lab_job_spec_batch_v1(j.batch_id) THEN public.lab_job_spec_consent_v1(j.batch_id,r.consent) ELSE r.consent#>>'{body,task_scope}' IN ('sales_sandbox','live_gtm_research') END) THEN RETURN NULL; END IF;$r$),
 ('public.collection_approved_job_price_v1()'::regprocedure,
  $m$ IF NEW.batch_id ~ '^pool-[a-f0-9]{64}$' THEN
   IF NEW.deepline_key_id IS NOT NULL THEN$m$,
  $r$ IF NEW.batch_id ~ '^pool-[a-f0-9]{64}$' THEN
   IF public.lab_job_spec_batch_v1(NEW.batch_id) THEN
     PERFORM public.lab_job_spec_check_funding_v1(NEW);
     IF TG_OP='UPDATE' THEN NEW.reward_rate_bps:=OLD.reward_rate_bps; ELSE NEW.reward_rate_bps:=13000; END IF;
     RETURN NEW;
   END IF;
   IF NEW.deepline_key_id IS NOT NULL THEN$r$),
 ('public.lab_job_spec_register_v1(jsonb,jsonb)'::regprocedure,
  $m$ RETURN jsonb_build_object('status','registered',$m$,
  $r$ PERFORM public.lab_job_spec_publish_v1(spec_hash);
 RETURN jsonb_build_object('status','registered',$r$)
) AS p(fn,marker,replacement);

DO $patch1022$
DECLARE p record; body text; attrs jsonb;
BEGIN
 FOR p IN SELECT * FROM pg_temp.spec1022_patches LOOP
  SELECT pg_get_functiondef(f.oid),to_jsonb(f)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc f WHERE f.oid=p.fn AND f.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,p.replacement))=2 THEN CONTINUE; END IF;  -- already patched
  IF cardinality(string_to_array(body,p.marker))<>2 OR cardinality(string_to_array(body,p.replacement))<>1
  THEN RAISE EXCEPTION 'unexpected spec branch predecessor in %',p.fn; END IF;
  EXECUTE replace(body,p.marker,p.replacement);
  IF (SELECT to_jsonb(f)-'prosrc' FROM pg_proc f WHERE f.oid=p.fn) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'spec branch changed function attributes of %',p.fn; END IF;
 END LOOP;
 -- Every patched function now names the spec lane exactly where its patch put it.
 IF EXISTS(SELECT FROM pg_temp.spec1022_patches p, pg_proc f
           WHERE f.oid=p.fn AND cardinality(string_to_array(pg_get_functiondef(f.oid),p.replacement))<>2)
 THEN RAISE EXCEPTION 'spec branches incomplete'; END IF;
END $patch1022$;

-- The CHECK branches: a spec job's shape (its batch hash prefix as commit, a spec case scenario, rate
-- 13000, no Deepline key), attempts 2 and 3 for a re-lease. The trigger binds that shape to a registered
-- slot, because a CHECK cannot read a table.
-- Each CHECK keeps its validation state: a validated one is re-validated after COMMIT (the table scan runs
-- outside the patch transaction), one that was NOT VALID stays so.
CREATE TEMP TABLE spec1022_validated AS SELECT conname FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND convalidated
   AND conname IN ('collection_synthetic_key_scope','collection_jobs_check5');
DO $checks1022$
DECLARE shape constant text:=$s$batch_id ~ '^pool-[0-9a-f]{64}$' AND mode='live' AND harness_commit=substr(batch_id,6,40)
   AND scenario_id ~ '^spec-[0-9a-f]{64}$' AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000
   AND slot BETWEEN 0 AND 4095 AND budget_microusd BETWEEN 1 AND 100000000$s$;
 c record; expr text;
BEGIN
 FOR c IN SELECT * FROM (VALUES ('collection_synthetic_key_scope',shape),
                                ('collection_jobs_check5',shape||' AND attempt BETWEEN 2 AND 3')) AS v(name,branch) LOOP
  SELECT pg_get_expr(conbin,conrelid) INTO STRICT expr FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass AND conname=c.name AND contype='c';
  IF strpos(expr,'spec-[0-9a-f]{64}')>0 THEN CONTINUE; END IF;
  EXECUTE format('ALTER TABLE public.collection_jobs DROP CONSTRAINT %I',c.name);
  EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT %I CHECK ((%s) OR (%s)) NOT VALID',c.name,expr,c.branch);
 END LOOP;
 IF NOT EXISTS(SELECT FROM pg_trigger WHERE tgrelid='public.collection_jobs'::regclass AND tgname='lab_job_spec_job_guard') THEN
  CREATE TRIGGER lab_job_spec_job_guard BEFORE INSERT ON public.collection_jobs
   FOR EACH ROW EXECUTE FUNCTION public.lab_job_spec_job_guard_v1();
 END IF;
END $checks1022$;

-- Specs registered before this migration get their batch and roster rows now (production has none).
DO $publish_existing1022$
DECLARE spec text;
BEGIN
 FOR spec IN SELECT spec_sha256 FROM public.lab_job_specs ORDER BY registered_at,spec_sha256 LOOP
  PERFORM public.lab_job_spec_publish_v1(spec);
 END LOOP;
END $publish_existing1022$;

DO $acl1022$
DECLARE f regprocedure; grantee text; functions regprocedure[];
 t regclass:='public.lab_job_spec_consent_terms'::regclass;
BEGIN
 functions:=ARRAY[
  'public.lab_job_spec_batch_v1(text)'::regprocedure,
  'public.lab_job_spec_consent_v1(text,jsonb)'::regprocedure,
  'public.lab_job_spec_exposure_v1(text,date)'::regprocedure,
  'public.lab_job_spec_room_v1(text,date,bigint)'::regprocedure,
  'public.lab_job_spec_enabled_v1(text)'::regprocedure,
  'public.lab_job_spec_max_leases_v1(text)'::regprocedure,
  'public.lab_job_spec_canary_complete_v1(text)'::regprocedure,
  'public.lab_job_spec_uncharged_v1(uuid)'::regprocedure,
  'public.lab_job_spec_route_held_v1(text,text,bigint,integer)'::regprocedure,
  'public.lab_job_spec_publish_v1(text)'::regprocedure,
  'public.lab_job_spec_check_funding_v1(public.collection_jobs)'::regprocedure,
  'public.lab_job_spec_check_job_v1(public.collection_jobs)'::regprocedure,
  'public.lab_job_spec_job_guard_v1()'::regprocedure,
  'public.lab_job_spec_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,
  'public.lab_job_spec_consume_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure];
 -- Internal to the owner's guards: no runtime role may call any of these directly.
 FOREACH f IN ARRAY functions LOOP
  EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',f);
  FOR grantee IN
   SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
   FROM pg_proc p, aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
   WHERE p.oid=f AND a.grantee<>p.proowner
  LOOP EXECUTE format('REVOKE ALL ON FUNCTION %s FROM %s',f,grantee); END LOOP;
  IF EXISTS(SELECT FROM pg_proc p, aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
            WHERE p.oid=f AND a.grantee<>p.proowner)
  THEN RAISE EXCEPTION '1022 function privileges differ: %',f; END IF;
 END LOOP;
 FOR grantee IN
  SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
  FROM pg_class c, aclexplode(coalesce(c.relacl,acldefault('r',c.relowner))) a
  WHERE c.oid=t AND a.grantee<>c.relowner
 LOOP EXECUTE format('REVOKE ALL ON TABLE %s FROM %s',t,grantee); END LOOP;
 IF EXISTS(SELECT FROM pg_class c, aclexplode(c.relacl) a WHERE c.oid=t AND a.grantee<>c.relowner)
 THEN RAISE EXCEPTION '1022 table privileges differ'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.spec1022_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.spec1022_acl)
 THEN RAISE EXCEPTION '1022 schema privileges changed'; END IF;
END $acl1022$;
NOTIFY pgrst,'reload schema';
COMMIT;
DO $validate1022$
DECLARE c text;
BEGIN
 FOR c IN SELECT conname FROM pg_temp.spec1022_validated ORDER BY conname LOOP
  EXECUTE format('ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT %I',c);
 END LOOP;
END $validate1022$;
DROP TABLE pg_temp.spec1022_validated;
