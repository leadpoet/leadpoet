-- Preserve the signed joint grants. New one-provider grants are identified by their
-- signed provider and terms, never by the presence of an operator-supplied key alone.
BEGIN;
SET LOCAL lock_timeout='8s';
SET LOCAL statement_timeout='90s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE FUNCTION pg_temp.research_replace(id regprocedure, before text, after text)
RETURNS void LANGUAGE plpgsql AS $$
DECLARE src text;
BEGIN
 SELECT pg_get_functiondef(id) INTO STRICT src;
 IF strpos(src,after)>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(src,before))<>2 THEN RAISE EXCEPTION 'unexpected predecessor for %',id; END IF;
 EXECUTE replace(src,before,after);
END $$;

DO $registration$
DECLARE fn regprocedure:='public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
BEGIN
 PERFORM pg_temp.research_replace(fn,
  $old$ELSIF p_consent#>>'{body,task_scope}'='live_gtm_research' THEN$old$,
  $new$ELSIF p_consent#>>'{body,task_scope}'='live_gtm_research' AND p_consent->'body' ? 'funded_provider' THEN
   IF NOT coalesce(p_mode='live' AND p_consent->>'round_id'='finney:71:locked-collection:live'
     AND p_consent->>'scope'='lab_arena.collection.register.v1' AND p_consent->>'hotkey'=p_hotkey
     AND jsonb_typeof(p_consent->'body')='object'
     AND (p_consent->'body')-ARRAY['terms_sha256','task_scope','credentials_sha256','priority','spend_limit_microusd','funded_provider','replaces_registration_id']='{}'::jsonb
     AND p_consent#>>'{body,terms_sha256}'='sha256:9d6e2a8814e18514a78b1961ab6fa7de744b95f84f6e318a146cc06d8fd828fd'
     AND p_consent#>>'{body,credentials_sha256}' ~ '^sha256:[a-f0-9]{64}$'
     AND jsonb_typeof(p_consent#>'{body,spend_limit_microusd}')='number'
     AND p_consent#>>'{body,spend_limit_microusd}'=p_cap::text AND p_cap BETWEEN 1 AND 10000000000
     AND jsonb_typeof(p_consent#>'{body,priority}')='number' AND p_consent#>>'{body,priority}' IN ('0','1')
     AND CASE p_consent#>>'{body,funded_provider}'
       WHEN 'openrouter' THEN jsonb_typeof(p_openrouter)='object' AND p_openrouter->>'ciphertext_b64' LIKE 'lov1.%'
         AND nullif(p_deepline,'null'::jsonb) IS NULL
       WHEN 'deepline' THEN jsonb_typeof(p_deepline)='object' AND p_deepline->>'ciphertext_b64' LIKE 'lov1.%'
         AND nullif(p_openrouter,'null'::jsonb) IS NULL ELSE false END,false)
    THEN RETURN jsonb_build_object('error','collection_consent_invalid'); END IF;
 ELSIF p_consent#>>'{body,task_scope}'='live_gtm_research' THEN$new$);
 PERFORM pg_temp.research_replace(fn,$old$ INSERT INTO public.collection_keys(key_id,registration_id,provider,miner_hotkey,submission_id,daily_cap_microusd,fingerprint,ciphertext_b64)
 VALUES((p_openrouter->>'key_id')::uuid,p_id,'openrouter',p_hotkey,'collection:'||p_id::text,p_cap,
        p_openrouter->>'fingerprint',p_openrouter->>'ciphertext_b64');$old$,$new$ IF nullif(p_openrouter,'null'::jsonb) IS NOT NULL THEN
 INSERT INTO public.collection_keys(key_id,registration_id,provider,miner_hotkey,submission_id,daily_cap_microusd,fingerprint,ciphertext_b64)
 VALUES((p_openrouter->>'key_id')::uuid,p_id,'openrouter',p_hotkey,'collection:'||p_id::text,p_cap,
        p_openrouter->>'fingerprint',p_openrouter->>'ciphertext_b64');
 END IF;$new$);
 PERFORM pg_temp.research_replace(fn,$old$WHERE registration_id=replacement_id
       AND status='running'$old$,$new$WHERE (registration_id=replacement_id OR deepline_key_id IN
        (SELECT key_id FROM public.collection_keys WHERE registration_id=replacement_id AND provider='deepline'))
       AND status='running'$new$);
END $registration$;

CREATE TEMP TABLE research_roles_822 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

-- Keep management access encrypted under the same miner-signed Phala purpose.
-- Only the vault can open this envelope. The original proof and refresh use
-- the same read-only provider endpoints, independent of claim eligibility.
ALTER TABLE public.collection_keys ADD COLUMN IF NOT EXISTS research_management_envelope text
 CHECK(research_management_envelope IS NULL OR (provider='openrouter' AND research_management_envelope LIKE 'lov1.%'
     AND length(research_management_envelope)<=16384));
DO $initial_room$
DECLARE fn regprocedure:='public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
BEGIN
 PERFORM pg_temp.research_replace(fn,$old$ IF p_mode='live' AND p_consent#>>'{body,task_scope}' IN ('sales_sandbox','live_gtm_research') AND p_openrouter ? 'provider_credit' THEN$old$,
 $new$ IF p_mode='live' AND p_consent#>>'{body,task_scope}'='live_gtm_research' AND p_consent->'body' ? 'funded_provider' THEN
   IF p_consent#>>'{body,funded_provider}'='openrouter' THEN
     IF coalesce(p_openrouter->>'management_envelope','') NOT LIKE 'lov1.%' OR jsonb_typeof(p_openrouter->'provider_credit') IS DISTINCT FROM 'object'
       THEN RAISE EXCEPTION 'missing sealed provider funding proof'; END IF;
     UPDATE public.collection_keys SET research_management_envelope=p_openrouter->>'management_envelope' WHERE key_id=(p_openrouter->>'key_id')::uuid;
   ELSE
     IF jsonb_typeof(p_deepline->'provider_credit') IS DISTINCT FROM 'object' THEN RAISE EXCEPTION 'missing provider funding proof'; END IF;
     PERFORM public.collection_save_credit_v1((p_deepline->>'key_id')::uuid,p_deepline->'provider_credit');
   END IF;
 END IF;
 IF p_mode='live' AND p_consent#>>'{body,task_scope}' IN ('sales_sandbox','live_gtm_research') AND p_openrouter ? 'provider_credit' THEN$new$);
END $initial_room$;
CREATE OR REPLACE FUNCTION public.collection_research_credit_due_v1() RETURNS jsonb
LANGUAGE sql VOLATILE SECURITY DEFINER SET search_path=pg_catalog AS $$
 WITH due AS MATERIALIZED (
  SELECT k.key_id,k.provider,k.fingerprint,k.ciphertext_b64,k.research_management_envelope,r.consent
  FROM public.collection_keys k JOIN public.collection_registrations r USING(registration_id)
  JOIN public.collection_provider_credit credit USING(key_id)
  WHERE r.consent#>>'{body,task_scope}'='live_gtm_research' AND r.consent#>>'{body,funded_provider}'=k.provider
   AND credit.checked_at<statement_timestamp()-interval '5 minutes' AND r.revoked_at IS NULL AND k.revoked_at IS NULL
  ORDER BY credit.checked_at,(r.consent#>>'{body,priority}')::integer DESC,r.created_at,r.registration_id
  LIMIT 4 FOR UPDATE OF credit SKIP LOCKED
 ), touched AS (
  UPDATE public.collection_provider_credit c SET checked_at=clock_timestamp() FROM due
  WHERE c.key_id=due.key_id RETURNING c.key_id,c.checked_at
 )
 SELECT coalesce(jsonb_agg(jsonb_build_object('key_id',d.key_id,'checked',t.checked_at::text,'consent',d.consent,
    'fingerprint',d.fingerprint,'sealed',jsonb_strip_nulls(jsonb_build_object('provider',d.provider,
     'envelope',d.ciphertext_b64,'management_envelope',d.research_management_envelope)))),'[]'::jsonb)
 FROM due d JOIN touched t USING(key_id);
$$;
CREATE OR REPLACE FUNCTION public.collection_research_credit_observed_v1(p_key uuid,p_checked timestamptz,p_proof jsonb) RETURNS boolean
LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path=pg_catalog AS $$
BEGIN
 PERFORM 1 FROM public.collection_provider_credit c JOIN public.collection_keys k USING(key_id)
 JOIN public.collection_registrations r USING(registration_id)
 WHERE c.key_id=p_key AND c.checked_at=p_checked AND c.checked_at>clock_timestamp()-interval '2 minutes'
   AND r.consent#>>'{body,task_scope}'='live_gtm_research' AND r.consent#>>'{body,funded_provider}'=k.provider
   AND k.revoked_at IS NULL AND r.revoked_at IS NULL FOR UPDATE OF c;
 IF NOT FOUND OR jsonb_typeof(p_proof) IS DISTINCT FROM 'object' THEN RETURN false; END IF;
 IF p_proof='{"provider_denied":true}'::jsonb THEN
  -- Exclude only this key. A denied key says nothing about another key in its wallet.
  UPDATE public.collection_provider_credit SET key_room=0 WHERE key_id=p_key AND observed_at IS NOT NULL;
  RETURN true;
 END IF;
 PERFORM public.collection_save_credit_v1(p_key,p_proof); RETURN true;
END $$;
ALTER FUNCTION public.collection_research_credit_due_v1() OWNER TO lab_arena_owner;
ALTER FUNCTION public.collection_research_credit_observed_v1(uuid,timestamptz,jsonb) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_research_credit_due_v1(),public.collection_research_credit_observed_v1(uuid,timestamptz,jsonb)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_research_credit_due_v1(),public.collection_research_credit_observed_v1(uuid,timestamptz,jsonb) TO lab_arena_service;

-- Deepline reports spendable credits after its holds. Reserve full outstanding
-- job room conservatively and debit later or unresolved charges across all signed
-- keys sharing the same hashed billing organization. A fresh verified observation
-- is required. Do not infer a spending limit from the account balance.
CREATE OR REPLACE FUNCTION public.collection_research_deepline_credit_v1(p_key uuid,p_job uuid)
RETURNS bigint LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 WITH credit AS MATERIALIZED (
   SELECT w.account,w.observed_at,w.account_room FROM public.collection_provider_credit original
   JOIN public.collection_provider_credit w ON w.account=original.account JOIN public.collection_keys k ON k.key_id=w.key_id
   WHERE original.key_id=p_key AND (original.key_room IS NULL OR original.key_room>0) AND k.provider='deepline' AND original.observed_at>statement_timestamp()-interval '15 minutes'
   ORDER BY w.observed_at DESC,w.key_id LIMIT 1
 ), keys AS MATERIALIZED (
   SELECT DISTINCT historic.key_id FROM credit w JOIN public.collection_provider_credit b USING(account)
   JOIN public.collection_keys k ON k.key_id=b.key_id JOIN public.collection_keys historic
    ON historic.provider='deepline' AND historic.fingerprint=k.fingerprint
 ), spent AS (
   SELECT j.job_id,
    coalesce(sum(CASE WHEN rc.cost_microusd IS NULL OR j.status='running' OR j.finished_at>=w.observed_at
       THEN coalesce(rc.cost_microusd,c.reserved_microusd) ELSE 0 END),0) used,
    CASE WHEN j.status='running' AND j.lease_expires_at>statement_timestamp() AND j.job_id IS DISTINCT FROM p_job THEN j.budget_microusd ELSE 0 END held
   FROM credit w JOIN public.collection_jobs j ON j.deepline_key_id IN (SELECT key_id FROM keys)
   LEFT JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id=j.deepline_key_id
   LEFT JOIN public.collection_call_receipts rc ON (rc.job_id,rc.request_id)=(c.job_id,c.request_id)
   GROUP BY j.job_id,w.observed_at
 )
 SELECT greatest(0,w.account_room-(SELECT coalesce(sum(greatest(used,held)),0) FROM spent))::bigint FROM credit w;
$$;
ALTER FUNCTION public.collection_research_deepline_credit_v1(uuid,uuid) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_research_deepline_credit_v1(uuid,uuid) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_research_key_room_v1(p_key uuid,p_job uuid)
RETURNS bigint LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 WITH key AS MATERIALIZED (
  SELECT k.* FROM public.collection_keys k JOIN public.collection_registrations r USING(registration_id)
  WHERE k.key_id=p_key AND r.mode='live' AND k.miner_hotkey=r.miner_hotkey
   AND r.consent#>>'{body,task_scope}'='live_gtm_research'
   AND r.consent#>>'{body,funded_provider}'=k.provider
 ), same_key AS MATERIALIZED (
  SELECT old.key_id FROM key k JOIN public.collection_keys old
   ON old.fingerprint=k.fingerprint AND old.provider=k.provider
 ), usage AS (
  SELECT c.job_id,sum(coalesce(rc.cost_microusd,c.reserved_microusd)) accounted
  FROM same_key old JOIN public.collection_calls c ON c.key_id=old.key_id
  LEFT JOIN public.collection_call_receipts rc USING(job_id,request_id)
  WHERE c.key_id=p_key OR rc.cost_microusd IS NULL GROUP BY c.job_id
 ), running AS (
  SELECT j.job_id,j.budget_microusd FROM public.collection_jobs j,key k
  WHERE (j.openrouter_key_id=p_key OR j.deepline_key_id=p_key) AND j.status='running'
    AND j.lease_expires_at>statement_timestamp() AND j.job_id IS DISTINCT FROM p_job
 )
 SELECT greatest(0,k.daily_cap_microusd-(SELECT coalesce(sum(greatest(coalesce(u.accounted,0),coalesce(r.budget_microusd,0))),0)
  FROM usage u FULL JOIN running r USING(job_id)))::bigint FROM key k;
$$;

-- Rank each licensed provider on its own. An insufficient normal key can fall
-- through to a signed reserve for that provider without moving the other key.
CREATE OR REPLACE FUNCTION public.collection_ranked_research_keys_v1(p_provider text,p_minimum bigint)
RETURNS TABLE(registration_id uuid,miner_hotkey text,key_id uuid,room bigint,priority integer,created_at timestamptz)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT r.registration_id,r.miner_hotkey,k.key_id,available.room,(r.consent#>>'{body,priority}')::int,r.created_at
 FROM public.collection_registrations r JOIN public.collection_keys k USING(registration_id)
 LEFT JOIN public.collection_provider_rooms_v1() credit ON credit.key_id=k.key_id AND p_provider='openrouter'
 CROSS JOIN LATERAL (SELECT CASE WHEN p_provider='openrouter'
   THEN least(coalesce(credit.provider_room,0),public.collection_research_key_room_v1(k.key_id,NULL))
   ELSE least(coalesce(public.collection_research_deepline_credit_v1(k.key_id,NULL),0),public.collection_research_key_room_v1(k.key_id,NULL)) END AS room OFFSET 0) available
 WHERE k.provider=p_provider AND k.miner_hotkey=r.miner_hotkey AND r.mode='live'
   AND r.revoked_at IS NULL AND k.revoked_at IS NULL
   AND r.consent#>>'{body,task_scope}'='live_gtm_research' AND r.consent#>>'{body,funded_provider}'=p_provider
   AND r.consent#>>'{body,terms_sha256}'='sha256:9d6e2a8814e18514a78b1961ab6fa7de744b95f84f6e318a146cc06d8fd828fd'
   AND available.room>=p_minimum AND NOT EXISTS(SELECT FROM public.collection_calls c JOIN public.collection_call_receipts rc USING(job_id,request_id)
     WHERE c.key_id=k.key_id AND rc.http_status IN (401,402) AND c.created_at>statement_timestamp()-interval '1 hour')
 ORDER BY (r.consent#>>'{body,priority}')::int DESC,available.room DESC,r.created_at,r.registration_id;
$$;
ALTER FUNCTION public.collection_research_key_room_v1(uuid,uuid) OWNER TO lab_arena_owner;
ALTER FUNCTION public.collection_ranked_research_keys_v1(text,bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_research_key_room_v1(uuid,uuid),
 public.collection_ranked_research_keys_v1(text,bigint) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

DO $claim$
DECLARE fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
BEGIN
 PERFORM pg_temp.research_replace(fn,' chosen_deepline uuid := NULL;',
  $new$ chosen_deepline uuid := NULL;
 separate_research boolean := research_pool AND p_routes->>'_research_payer_selection'='signed-provider-grants-v1' AND p_routes->>'_research_registration' IS NULL;$new$);
 PERFORM pg_temp.research_replace(fn,$old$IF research_pool THEN
       SELECT coalesce(max(room),0),coalesce(max(room) FILTER(WHERE priority=1),0)$old$,
  $new$IF separate_research THEN
       SELECT least(coalesce(max(room) FILTER (WHERE provider='openrouter'),0),coalesce(max(room) FILTER (WHERE provider='deepline'),0)),
        least(coalesce(max(room) FILTER (WHERE provider='openrouter' AND priority=1),0),coalesce(max(room) FILTER (WHERE provider='deepline' AND priority=1),0))
       INTO available,normal_funds
       FROM (SELECT 'openrouter'::text provider,room,priority FROM public.collection_ranked_research_keys_v1('openrouter',1)
             UNION ALL SELECT 'deepline',room,priority FROM public.collection_ranked_research_keys_v1('deepline',1)) funds;
       available:=least(available,trunc(greatest(0,gov_limit-public.collection_epoch_liability_v1(p_epoch))::numeric*10000/15000)::bigint);
     ELSIF research_pool THEN
       SELECT coalesce(max(room),0),coalesce(max(room) FILTER(WHERE priority=1),0)$new$);
 PERFORM pg_temp.research_replace(fn,$old$ IF pooled AND research_pool THEN$old$,
  $new$ IF separate_research THEN
   day_utc:=(clock_timestamp() AT TIME ZONE 'UTC')::date;
   SELECT o.registration_id,o.miner_hotkey,o.key_id openrouter_key_id,d.key_id deepline_key_id,d.registration_id tool_registration
   INTO enrollment FROM (SELECT * FROM public.collection_ranked_research_keys_v1('openrouter',spending) ORDER BY priority DESC,room DESC,created_at,registration_id LIMIT 1) o
   CROSS JOIN (SELECT * FROM public.collection_ranked_research_keys_v1('deepline',spending) ORDER BY priority DESC,room DESC,created_at,registration_id LIMIT 1) d;
   IF NOT FOUND THEN RETURN NULL; END IF;
   -- The shared claim lock serializes assignment. Lock both keys and both grants
   -- through insertion to exclude revocations and concurrent top-ups.
   PERFORM 1 FROM public.collection_registrations r JOIN public.collection_keys k USING(registration_id)
     WHERE k.key_id IN (enrollment.openrouter_key_id,enrollment.deepline_key_id)
       AND r.revoked_at IS NULL AND k.revoked_at IS NULL ORDER BY r.registration_id FOR UPDATE OF r,k;
   GET DIAGNOSTICS remaining = ROW_COUNT;
   IF remaining<>2 THEN RETURN NULL; END IF;
   chosen_deepline:=enrollment.deepline_key_id;
 ELSIF pooled AND research_pool THEN$new$);
END $claim$;

DO $provider_binding$
DECLARE
 approve regprocedure:='public.collection_approved_job_price_v1()'::regprocedure;
 reserve_fn regprocedure:='public.collection_reserve_call_v1(uuid,text,text,text,text,bigint)'::regprocedure;
 request_fn regprocedure:='public.collection_consume_research_request_v1(uuid,text,text,uuid,text,text,text,uuid,text,text,text,text,bigint)'::regprocedure;
 credential regprocedure:='public.collection_credential_v1(uuid,text,text)'::regprocedure;
BEGIN
 PERFORM pg_temp.research_replace(approve,
  'JOIN public.collection_keys d ON d.registration_id=r.registration_id AND d.key_id=NEW.deepline_key_id',
  'JOIN public.collection_keys d ON d.key_id=NEW.deepline_key_id
      JOIN public.collection_registrations tool ON tool.registration_id=d.registration_id');
 PERFORM pg_temp.research_replace(approve,$old$AND d.provider='deepline' AND d.miner_hotkey=r.miner_hotkey$old$,
  $new$AND d.provider='deepline' AND d.miner_hotkey=tool.miner_hotkey AND tool.mode='live' AND tool.revoked_at IS NULL
       AND tool.consent#>>'{body,task_scope}'='live_gtm_research'$new$);
 PERFORM pg_temp.research_replace(approve,
  $old$AND r.consent#>>'{body,task_scope}'='live_gtm_research' AND r.consent#>>'{body,terms_sha256}'=b.experiment_terms_hash$old$,
  $new$AND r.consent#>>'{body,task_scope}'='live_gtm_research' AND
       ((d.registration_id=r.registration_id AND r.consent#>>'{body,terms_sha256}'=b.experiment_terms_hash)
         OR (r.consent#>>'{body,funded_provider}'='openrouter' AND tool.consent#>>'{body,funded_provider}'='deepline'
             AND r.consent#>>'{body,terms_sha256}'='sha256:9d6e2a8814e18514a78b1961ab6fa7de744b95f84f6e318a146cc06d8fd828fd'
             AND tool.consent#>>'{body,terms_sha256}'=r.consent#>>'{body,terms_sha256}'))$new$);
 PERFORM pg_temp.research_replace(credential,'WHERE registration_id=j.registration_id))','WHERE registration_id=k.registration_id))');
 PERFORM pg_temp.research_replace(reserve_fn,'AND provider=p_provider AND miner_hotkey=j.miner_hotkey AND revoked_at IS NULL FOR UPDATE;',
  $new$AND provider=p_provider AND (miner_hotkey=j.miner_hotkey OR
       (p_provider='deepline' AND j.batch_id LIKE 'pool-%' AND EXISTS(SELECT FROM public.collection_registrations r
        WHERE r.registration_id=collection_keys.registration_id AND r.miner_hotkey=collection_keys.miner_hotkey
         AND r.consent#>>'{body,funded_provider}'='deepline' AND r.consent#>>'{body,task_scope}'='live_gtm_research')))
    AND revoked_at IS NULL FOR UPDATE;$new$);
 PERFORM pg_temp.research_replace(reserve_fn,$old$ELSE public.collection_pool_available_v1(j.openrouter_key_id,j.job_id) END)<p_amount$old$,
 $new$WHEN j.deepline_key_id IS NOT NULL AND EXISTS (SELECT FROM public.collection_registrations r WHERE r.registration_id=k.registration_id AND r.consent->'body' ? 'funded_provider')
       THEN least(coalesce(public.collection_research_key_room_v1(k.key_id,j.job_id),0),CASE WHEN p_provider='deepline' THEN coalesce(public.collection_research_deepline_credit_v1(k.key_id,j.job_id),0) ELSE k.daily_cap_microusd END)
       ELSE public.collection_pool_available_v1(j.openrouter_key_id,j.job_id) END)<p_amount$new$);
 PERFORM pg_temp.research_replace(request_fn,
 'j.registration_id=p_registration AND j.model=p_model',
 $new$(j.registration_id=p_registration OR (p_registration IS NULL AND r.consent#>>'{body,funded_provider}'='openrouter')) AND j.model=p_model$new$);
 PERFORM pg_temp.research_replace(request_fn,
 $old$JOIN public.collection_registrations r ON r.registration_id=j.registration_id
 JOIN public.collection_keys k ON k.key_id=j.deepline_key_id AND k.registration_id=r.registration_id$old$,
 $new$JOIN public.collection_keys k ON k.key_id=j.deepline_key_id
 JOIN public.collection_registrations r ON r.registration_id=k.registration_id$new$);
 PERFORM pg_temp.research_replace(request_fn,$old$AND j.registration_id=p_registration AND j.mode='live' AND j.status='running'$old$,
 $new$AND (r.registration_id=p_registration OR (p_registration IS NULL AND r.consent#>>'{body,funded_provider}'='deepline')) AND j.mode='live' AND j.status='running'$new$);
 PERFORM pg_temp.research_replace(request_fn,'AND j.miner_hotkey=p_hotkey AND r.miner_hotkey=p_hotkey AND k.miner_hotkey=p_hotkey',
 $new$AND (j.registration_id=r.registration_id OR r.consent#>>'{body,funded_provider}'='deepline')
   AND r.miner_hotkey=p_hotkey AND k.miner_hotkey=p_hotkey$new$);
END $provider_binding$;

-- Allocate the already approved total; both external providers have immutable original
-- receipts. The existing single microdollar of rounding, when present, goes to OpenRouter.
CREATE OR REPLACE FUNCTION public.collection_job_payees_v1(j public.collection_jobs)
RETURNS TABLE(miner_hotkey text,price_microusd bigint)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE d public.collection_keys; generator_cost bigint; tool_cost bigint; generator_target bigint; pending bigint;
BEGIN
 IF j.deepline_key_id IS NOT NULL THEN
  SELECT * INTO STRICT d FROM public.collection_keys WHERE key_id=j.deepline_key_id;
 END IF;
 IF d.miner_hotkey IS NULL OR d.miner_hotkey=j.miner_hotkey THEN
  RETURN QUERY SELECT j.miner_hotkey,j.price_microusd; RETURN;
 END IF;
 IF j.mode<>'live' OR j.batch_id NOT LIKE 'pool-%' OR j.status<>'accepted' OR j.reward_rate_bps<>15000
 OR NOT EXISTS(SELECT FROM public.collection_registrations r WHERE r.registration_id=d.registration_id
   AND r.miner_hotkey=d.miner_hotkey AND r.consent#>>'{body,funded_provider}'='deepline') THEN
  RAISE EXCEPTION 'invalid cross-provider research funding';
 END IF;
 SELECT coalesce(sum(r.cost_microusd) FILTER(WHERE c.key_id=j.openrouter_key_id),0),
        coalesce(sum(r.cost_microusd) FILTER(WHERE c.key_id=j.deepline_key_id),0),
        count(*) FILTER(WHERE r.cost_microusd IS NULL OR
         (c.provider='openrouter' AND c.key_id IS DISTINCT FROM j.openrouter_key_id) OR
         (c.provider='deepline' AND c.key_id IS DISTINCT FROM j.deepline_key_id))
 INTO generator_cost,tool_cost,pending FROM public.collection_calls c
 LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
 WHERE c.job_id=j.job_id AND c.provider IN ('openrouter','deepline');
 generator_target:=(generator_cost*15000+9999)/10000;
 IF pending<>0 OR ((generator_cost+tool_cost)*15000+9999)/10000<>j.price_microusd THEN
  RAISE EXCEPTION 'accepted research costs do not reconcile with original receipts';
 END IF;
 RETURN QUERY SELECT j.miner_hotkey,generator_target WHERE generator_target>0
 UNION ALL SELECT d.miner_hotkey,j.price_microusd-generator_target WHERE j.price_microusd>generator_target;
END $$;
ALTER FUNCTION public.collection_job_payees_v1(public.collection_jobs) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_job_payees_v1(public.collection_jobs) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- Preserve previously signed forfeits and make the same rule independent for each payer.
DO $forfeit$
DECLARE p text[];
BEGIN
 SELECT array_agg(a.attname ORDER BY i.pos) INTO p
 FROM pg_constraint c CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY i(num,pos)
 JOIN pg_attribute a ON a.attrelid='public.collection_forfeited_jobs'::regclass AND a.attnum=i.num
 WHERE c.conrelid='public.collection_forfeited_jobs'::regclass AND c.contype='p';
 IF p=ARRAY['job_id'] THEN
   ALTER TABLE public.collection_forfeited_jobs DROP CONSTRAINT collection_forfeited_jobs_pkey;
   ALTER TABLE public.collection_forfeited_jobs ADD PRIMARY KEY(job_id,miner_hotkey);
 ELSIF p IS DISTINCT FROM ARRAY['job_id','miner_hotkey'] THEN RAISE EXCEPTION 'unexpected existing forfeit key'; END IF;
END $forfeit$;

DO $rewards$
DECLARE quotes regprocedure:='public.collection_reward_quotes_v1(bigint)'::regprocedure;
 statement regprocedure:='public.collection_reward_statement_v1(text)'::regprocedure;
 state_guard regprocedure:='public.collection_reward_state_guard_v1()'::regprocedure;
 cursor_fn regprocedure:='public.collection_vault_receipts_v1(text,text,bigint,uuid,text,integer)'::regprocedure;
BEGIN
 PERFORM pg_temp.research_replace(quotes,$old$SELECT j.job_id, j.miner_hotkey, j.price_microusd, j.artifact_sha256
  FROM public.collection_jobs j$old$,$new$SELECT j.job_id, share.miner_hotkey, share.price_microusd, j.artifact_sha256
  FROM public.collection_jobs j CROSS JOIN LATERAL public.collection_job_payees_v1(j) share$new$);
 PERFORM pg_temp.research_replace(quotes,'x.job_id=j.job_id)','x.job_id=j.job_id AND x.miner_hotkey=share.miner_hotkey)');
 PERFORM pg_temp.research_replace(quotes,'b.miner_hotkey=j.miner_hotkey','b.miner_hotkey=share.miner_hotkey');
 PERFORM pg_temp.research_replace(quotes,$old$'job_count',count(*)$old$,$new$'job_count',count(DISTINCT job_id)$new$);
 PERFORM pg_temp.research_replace(quotes,$old$ORDER BY job_id),''$old$,$new$ORDER BY job_id,miner_hotkey),''$new$);
 PERFORM pg_temp.research_replace(statement,$old$FROM public.collection_jobs j WHERE j.mode='live' AND j.status='accepted' AND j.miner_hotkey=p_hotkey$old$,
 $new$FROM public.collection_jobs j CROSS JOIN LATERAL public.collection_job_payees_v1(j) share
  WHERE j.mode='live' AND j.status='accepted' AND share.miner_hotkey=p_hotkey AND
  (j.miner_hotkey=p_hotkey OR j.deepline_key_id IN (SELECT key_id FROM public.collection_keys WHERE miner_hotkey=p_hotkey AND provider='deepline'))$new$);
 PERFORM pg_temp.research_replace(statement,'sum(j.price_microusd) quote','sum(share.price_microusd) quote');
 PERFORM pg_temp.research_replace(statement,'x.job_id=j.job_id)','x.job_id=j.job_id AND x.miner_hotkey=p_hotkey)');
 PERFORM pg_temp.research_replace(state_guard,'SELECT j.job_id,j.miner_hotkey,NEW.epoch,j.price_microusd FROM public.collection_jobs j',
 'SELECT j.job_id,share.miner_hotkey,NEW.epoch,share.price_microusd FROM public.collection_jobs j CROSS JOIN LATERAL public.collection_job_payees_v1(j) share');
 PERFORM pg_temp.research_replace(state_guard,'AND j.miner_hotkey IN (SELECT miner_hotkey FROM public.collection_open_logging_findings_v1())
  ON CONFLICT DO NOTHING','AND share.miner_hotkey IN (SELECT miner_hotkey FROM public.collection_open_logging_findings_v1())
  ON CONFLICT DO NOTHING');
 PERFORM pg_temp.research_replace(cursor_fn,'WHERE j.job_id=p_job AND j.miner_hotkey=p_hotkey AND j.mode=p_mode',
 'WHERE j.job_id=p_job AND j.mode=p_mode AND EXISTS (SELECT FROM public.collection_calls c JOIN public.collection_keys k USING(key_id)
     WHERE c.job_id=j.job_id AND c.request_id=p_request AND k.miner_hotkey=p_hotkey)');
 PERFORM pg_temp.research_replace(cursor_fn,'WHERE j.miner_hotkey=p_hotkey AND j.mode=p_mode AND j.created_at',
 'JOIN public.collection_keys k ON k.key_id=c.key_id AND k.miner_hotkey=p_hotkey
   WHERE j.mode=p_mode AND j.created_at');
END $rewards$;

-- Trainer-only consent readback: keep the second signed registration alongside
-- the original job. It is carried into the licensed private training export.
DO $consents$
DECLARE fn regprocedure:='public.collection_training_consents_v1(text)'::regprocedure;
BEGIN
 PERFORM pg_temp.research_replace(fn,
  $old$'priority',(r.consent#>>'{body,priority}')::int) ELSE '{}'::jsonb END funding,$old$,
  $new$'priority',(r.consent#>>'{body,priority}')::int) ||
    CASE WHEN r.consent#>>'{body,funded_provider}'='openrouter' THEN jsonb_build_object('deepline_funder',(
       SELECT jsonb_build_object('registration_id',dr.registration_id,'miner_hotkey',dr.miner_hotkey,
        'owner_coldkey',dr.owner_coldkey,'consent',dr.consent,'limit',d.daily_cap_microusd,
        'settled_microusd',(SELECT coalesce(sum(rc.cost_microusd),0) FROM public.collection_calls c
          JOIN public.collection_call_receipts rc USING(job_id,request_id) WHERE c.job_id=j.job_id AND c.key_id=d.key_id))
       FROM public.collection_keys d JOIN public.collection_registrations dr USING(registration_id)
       WHERE d.key_id=j.deepline_key_id AND d.provider='deepline' AND dr.miner_hotkey=d.miner_hotkey
         AND dr.consent#>>'{body,funded_provider}'='deepline'))
    ELSE '{}'::jsonb END ELSE '{}'::jsonb END funding,$new$);
END $consents$;

DO $late_receipts$
BEGIN
 PERFORM pg_temp.research_replace('public.collection_billing_subject_v1(uuid,text)'::regprocedure,
 'AND enrollment.registration_id=j.registration_id AND enrollment.miner_hotkey=j.miner_hotkey',
 $new$AND ((enrollment.registration_id=j.registration_id AND enrollment.miner_hotkey=j.miner_hotkey)
      OR (c.provider='deepline' AND k.key_id=j.deepline_key_id AND k.miner_hotkey=enrollment.miner_hotkey
          AND enrollment.consent#>>'{body,funded_provider}'='deepline'))$new$);
 PERFORM pg_temp.research_replace('public.collection_settle_generation_v1(uuid,text,text,text,text,bigint)'::regprocedure,
 'AND k.registration_id=j.registration_id AND k.provider=c.provider',
 $new$AND (k.registration_id=j.registration_id OR (c.provider='deepline' AND k.key_id=j.deepline_key_id AND
  EXISTS(SELECT FROM public.collection_registrations payer WHERE payer.registration_id=k.registration_id
    AND payer.miner_hotkey=k.miner_hotkey AND payer.consent#>>'{body,funded_provider}'='deepline')))
  AND k.provider=c.provider$new$);
END $late_receipts$;

DO $personal$
DECLARE fn regprocedure:='public.collection_statement_v1(text,text)'::regprocedure;
BEGIN
 PERFORM pg_temp.research_replace(fn,'END pool_info',
  $new$END || CASE WHEN r.consent->'body' ? 'funded_provider'
   THEN jsonb_build_object('funded_provider',r.consent#>>'{body,funded_provider}') ELSE '{}'::jsonb END pool_info$new$);
 PERFORM pg_temp.research_replace(fn,$old$'available_microusd',CASE WHEN r.revoked_at IS NULL$old$,
 $new$'available_microusd',CASE WHEN r.consent->'body' ? 'funded_provider' AND r.revoked_at IS NULL AND k.revoked_at IS NULL
    THEN public.collection_research_key_room_v1(k.key_id,NULL) WHEN r.revoked_at IS NULL$new$);
 PERFORM pg_temp.research_replace(fn,$old$WHERE k.registration_id=r.registration_id AND k.provider='openrouter') END || CASE$old$,
 $new$WHERE k.registration_id=r.registration_id AND k.provider=coalesce(r.consent#>>'{body,funded_provider}','openrouter')) END || CASE$new$);
 PERFORM pg_temp.research_replace(fn,'j.budget_microusd,j.price_microusd,j.quality,j.reward_rate_bps',
 $new$j.budget_microusd,CASE WHEN j.status='accepted' AND j.deepline_key_id IS NOT NULL
    THEN coalesce((SELECT s.price_microusd FROM public.collection_job_payees_v1(j) s WHERE s.miner_hotkey=p_hotkey),0)
    ELSE j.price_microusd END AS price_microusd,j.quality,j.reward_rate_bps$new$);
 PERFORM pg_temp.research_replace(fn,'FROM public.collection_jobs j WHERE j.miner_hotkey=p_hotkey AND j.mode=p_mode',
 $new$FROM public.collection_jobs j WHERE (j.miner_hotkey=p_hotkey OR j.deepline_key_id IN
    (SELECT key_id FROM public.collection_keys WHERE provider='deepline' AND miner_hotkey=p_hotkey)) AND j.mode=p_mode$new$);
 PERFORM pg_temp.research_replace(fn,'WHERE c.job_id=j.job_id AND c.key_id IS NOT NULL',
 'WHERE c.job_id=j.job_id AND c.key_id IN (SELECT key_id FROM public.collection_keys WHERE miner_hotkey=p_hotkey)');
 PERFORM pg_temp.research_replace(fn,'LEFT JOIN public.collection_forfeited_jobs x ON x.job_id=original_job.job_id',
 'LEFT JOIN public.collection_forfeited_jobs x ON x.job_id=original_job.job_id AND x.miner_hotkey=p_hotkey');
 PERFORM pg_temp.research_replace(fn,$old$'amount_microusd',original_job.price_microusd$old$,$new$'amount_microusd',j.price_microusd$new$);
 PERFORM pg_temp.research_replace(fn,'OR (original_job.miner_hotkey IN','OR (p_hotkey IN');
END $personal$;

DO $acl$
BEGIN
 IF NOT(SELECT had_create FROM research_roles_822) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM research_roles_822) THEN RAISE EXCEPTION 'schema ACL differs'; END IF;
END $acl$;
COMMIT;
