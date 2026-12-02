-- Public-company Firecrawl funding is a separate signed opt-in. Its fixed price
-- comes from the actual enrolled provider account and applies to one request shape.
BEGIN;
SET LOCAL lock_timeout='8s';
SET LOCAL statement_timeout='90s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE research_roles_826 ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

ALTER TABLE public.collection_provider_credit ADD COLUMN IF NOT EXISTS public_html_price_microusd bigint
 CHECK(public_html_price_microusd=2000);

CREATE FUNCTION pg_temp.research_patch(id regprocedure, before text, after text)
RETURNS void LANGUAGE plpgsql AS $$
DECLARE src text;
BEGIN
 SELECT pg_get_functiondef(id) INTO STRICT src;
 IF strpos(src,after)>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(src,before))<>2 THEN RAISE EXCEPTION 'unexpected predecessor for %',id; END IF;
 EXECUTE replace(src,before,after);
END $$;

-- The timestamp is the existing authenticated provider observation. A new
-- unpriced/unsupported observation clears the old quote. Older reads cannot
-- overwrite a newer balance or price.
CREATE OR REPLACE FUNCTION public.collection_save_research_credit_v1(p_key uuid,p_proof jsonb)
RETURNS void LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE price bigint;
BEGIN
 IF p_proof ? 'research_tool_prices' THEN
  IF p_proof->'research_tool_prices' IS DISTINCT FROM '{"firecrawl-basic-html-markdown-v1":2000}'::jsonb OR NOT EXISTS(
   SELECT FROM public.collection_keys k JOIN public.collection_registrations r USING(registration_id)
   WHERE k.key_id=p_key AND k.provider='deepline' AND r.consent#>>'{body,source_profile}'='public-company-html-v1'
     AND r.consent#>>'{body,terms_sha256}'='sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08')
   THEN RAISE EXCEPTION 'invalid scoped public provider quote'; END IF;
  price:=2000;
 END IF;
 PERFORM public.collection_save_credit_v1(p_key,p_proof-'research_tool_prices');
 UPDATE public.collection_provider_credit SET public_html_price_microusd=price
 WHERE key_id=p_key AND observed_at=least((p_proof->>'observed_at')::timestamptz,checked_at);
END $$;

CREATE OR REPLACE FUNCTION public.collection_research_price_v1(p_job uuid,p_lease text,p_tariff text)
RETURNS bigint LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT c.public_html_price_microusd FROM public.collection_jobs j JOIN public.collection_keys k ON k.key_id=j.deepline_key_id
 JOIN public.collection_registrations r ON r.registration_id=k.registration_id JOIN public.collection_provider_credit c ON c.key_id=k.key_id
 WHERE p_tariff='firecrawl-basic-html-markdown-v1' AND j.mode='live' AND j.status='running'
  AND j.lease_token_hash=p_lease AND j.lease_expires_at>statement_timestamp()
  AND r.mode='live' AND r.revoked_at IS NULL AND k.revoked_at IS NULL AND r.miner_hotkey=k.miner_hotkey
  AND r.consent#>>'{body,funded_provider}'='deepline' AND r.consent#>>'{body,source_profile}'='public-company-html-v1'
  AND r.consent#>>'{body,terms_sha256}'='sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08'
  AND c.observed_at>statement_timestamp()-interval '15 minutes' AND coalesce(c.key_room,1)>0;
$$;

-- One set of rules for remaining grant room, shared wallets, cooldown and priority.
-- The original interface retains the original terms for all existing callers.
CREATE OR REPLACE FUNCTION public.collection_ranked_research_keys_v1(p_provider text,p_minimum bigint,p_tariff text)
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
   AND (p_tariff IS NULL AND r.consent#>>'{body,terms_sha256}'='sha256:9d6e2a8814e18514a78b1961ab6fa7de744b95f84f6e318a146cc06d8fd828fd' OR
      (p_provider='deepline' AND p_tariff='firecrawl-basic-html-markdown-v1'
       AND r.consent#>>'{body,source_profile}'='public-company-html-v1'
       AND r.consent#>>'{body,terms_sha256}'='sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08'
       AND EXISTS (SELECT FROM public.collection_provider_credit pc WHERE pc.key_id=k.key_id AND pc.public_html_price_microusd=2000
                   AND pc.observed_at>statement_timestamp()-interval '15 minutes')))
   AND available.room>=p_minimum AND NOT EXISTS(SELECT FROM public.collection_calls c JOIN public.collection_call_receipts rc USING(job_id,request_id)
     WHERE c.key_id=k.key_id AND rc.http_status IN (401,402) AND c.created_at>statement_timestamp()-interval '1 hour')
 ORDER BY (r.consent#>>'{body,priority}')::int DESC,available.room DESC,r.created_at,r.registration_id;
$$;
CREATE OR REPLACE FUNCTION public.collection_ranked_research_keys_v1(p_provider text,p_minimum bigint)
RETURNS TABLE(registration_id uuid,miner_hotkey text,key_id uuid,room bigint,priority integer,created_at timestamptz)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT * FROM public.collection_ranked_research_keys_v1(p_provider,p_minimum,NULL);
$$;

DO $patch$
DECLARE reg regprocedure:='public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
 claim regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 approve regprocedure:='public.collection_approved_job_price_v1()'::regprocedure;
 observe regprocedure:='public.collection_research_credit_observed_v1(uuid,timestamptz,jsonb)'::regprocedure;
 statement regprocedure:='public.collection_statement_v1(text,text)'::regprocedure;
BEGIN
 PERFORM pg_temp.research_patch(reg,$o$'funded_provider','replaces_registration_id'$o$,$n$'funded_provider','source_profile','replaces_registration_id'$n$);
 PERFORM pg_temp.research_patch(reg,$o$AND p_consent#>>'{body,terms_sha256}'='sha256:9d6e2a8814e18514a78b1961ab6fa7de744b95f84f6e318a146cc06d8fd828fd'$o$,
 $n$AND ((NOT p_consent->'body' ? 'source_profile' AND p_consent#>>'{body,terms_sha256}'='sha256:9d6e2a8814e18514a78b1961ab6fa7de744b95f84f6e318a146cc06d8fd828fd')
      OR (p_consent#>>'{body,funded_provider}'='deepline' AND p_consent#>>'{body,source_profile}'='public-company-html-v1'
          AND p_consent#>>'{body,terms_sha256}'='sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08'))$n$);
 PERFORM pg_temp.research_patch(reg,$o$IF NOT FOUND THEN RETURN jsonb_build_object('error','collection_replacement_conflict'); END IF;$o$,
 $n$IF NOT FOUND OR replacement.consent#>>'{body,funded_provider}' IS DISTINCT FROM p_consent#>>'{body,funded_provider}'
    OR replacement.consent#>>'{body,source_profile}' IS DISTINCT FROM p_consent#>>'{body,source_profile}'
    THEN RETURN jsonb_build_object('error','collection_replacement_conflict'); END IF;$n$);
 PERFORM pg_temp.research_patch(reg,$o$public.collection_save_credit_v1((p_deepline->>'key_id')::uuid,p_deepline->'provider_credit')$o$,
   $n$public.collection_save_research_credit_v1((p_deepline->>'key_id')::uuid,p_deepline->'provider_credit')$n$);
 PERFORM pg_temp.research_patch(observe,'public.collection_save_credit_v1(p_key,p_proof)','public.collection_save_research_credit_v1(p_key,p_proof)');
 PERFORM pg_temp.research_patch(claim,$o$public.collection_ranked_research_keys_v1('deepline',1)$o$,
   $n$public.collection_ranked_research_keys_v1('deepline',1,p_routes->>'_required_research_tariff')$n$);
 PERFORM pg_temp.research_patch(claim,$o$public.collection_ranked_research_keys_v1('deepline',spending)$o$,
   $n$public.collection_ranked_research_keys_v1('deepline',spending,p_routes->>'_required_research_tariff')$n$);
 PERFORM pg_temp.research_patch(approve,$o$AND tool.consent#>>'{body,terms_sha256}'=r.consent#>>'{body,terms_sha256}'$o$,
 $n$AND (tool.consent#>>'{body,terms_sha256}'=r.consent#>>'{body,terms_sha256}' OR
       (tool.consent#>>'{body,terms_sha256}'='sha256:eb5fb1e48f8634562b6527e1f4e75a9d80256da4da81e671bc74f3892c246c08'
       AND tool.consent#>>'{body,source_profile}'='public-company-html-v1' AND EXISTS
        (SELECT FROM public.collection_provider_credit pc WHERE pc.key_id=d.key_id AND pc.public_html_price_microusd=2000
          AND pc.observed_at>statement_timestamp()-interval '15 minutes')))$n$);
 PERFORM pg_temp.research_patch(statement,$o$jsonb_build_object('funded_provider',r.consent#>>'{body,funded_provider}')$o$,
 $n$jsonb_strip_nulls(jsonb_build_object('funded_provider',r.consent#>>'{body,funded_provider}','source_profile',r.consent#>>'{body,source_profile}'))$n$);
END $patch$;
ALTER FUNCTION public.collection_save_research_credit_v1(uuid,jsonb) OWNER TO lab_arena_owner;
ALTER FUNCTION public.collection_ranked_research_keys_v1(text,bigint,text) OWNER TO lab_arena_owner;
ALTER FUNCTION public.collection_research_price_v1(uuid,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_save_research_credit_v1(uuid,jsonb),public.collection_ranked_research_keys_v1(text,bigint,text),
 public.collection_research_price_v1(uuid,text,text) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_research_price_v1(uuid,text,text) TO lab_arena_service;
DO $acl$
BEGIN
 IF NOT(SELECT had_create FROM research_roles_826) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM research_roles_826) THEN RAISE EXCEPTION 'schema ACL differs'; END IF;
END $acl$;
COMMIT;
