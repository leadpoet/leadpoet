-- Protect prospective miner-funded model dispatch. Historical jobs, independent
-- provider bills, accepted targets, signed weights and archived training data stand.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE outcome_834_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $index$
BEGIN
 IF NOT EXISTS (SELECT FROM pg_index i JOIN pg_class idx ON idx.oid=i.indexrelid JOIN pg_class t ON t.oid=i.indrelid
   WHERE i.indexrelid=to_regclass('public.collection_recent_terminal_draws_by_key_model')
     AND i.indrelid='public.collection_jobs'::regclass AND i.indisvalid AND i.indisready AND idx.relowner=t.relowner
     AND pg_get_indexdef(i.indexrelid) =
       'CREATE INDEX collection_recent_terminal_draws_by_key_model ON public.collection_jobs USING btree (openrouter_key_id, model, finished_at DESC, job_id DESC) WHERE ((mode = ''live''::text) AND (status = ANY (ARRAY[''accepted''::text, ''rejected''::text, ''failed''::text])))'
 ) THEN RAISE EXCEPTION 'terminal draw index 833 is missing or differs'; END IF;
END $index$;

CREATE OR REPLACE FUNCTION public.collection_loss_limited_keys_v1(routes jsonb)
 RETURNS TABLE(model text,key_id uuid) LANGUAGE sql STABLE SECURITY INVOKER SET search_path=pg_catalog AS $loss$
 SELECT requested.model,active.key_id
 FROM public.collection_keys active
 CROSS JOIN jsonb_each_text(routes) requested(model,route)
 CROSS JOIN LATERAL (
   -- Same physical key across renewals, regardless of registration/hotkey.
   -- Only the latest eight terminal outcomes on the exact requested route,
   -- within the past hour, can influence the next draw.
   WITH recent AS MATERIALIZED (
     SELECT history.* FROM public.collection_keys previous
     CROSS JOIN LATERAL (
       SELECT j.job_id,j.openrouter_key_id,j.deepline_key_id,j.miner_hotkey,j.status,j.price_microusd,j.reward_rate_bps,j.finished_at
       FROM public.collection_jobs j JOIN public.collection_governed_jobs g USING(job_id)
       WHERE j.openrouter_key_id=previous.key_id AND j.model=requested.model AND g.route=requested.route
         AND j.mode='live' AND j.status IN ('accepted','rejected','failed')
         AND j.finished_at BETWEEN statement_timestamp()-interval '1 hour' AND statement_timestamp()
       ORDER BY j.finished_at DESC,j.job_id DESC LIMIT 8
     ) history
     WHERE previous.provider='openrouter' AND previous.fingerprint=active.fingerprint
     ORDER BY history.finished_at DESC,history.job_id DESC LIMIT 8
   ), priced AS (
     SELECT j.finished_at,j.job_id,j.status,bill.amount,
       CASE WHEN j.price_microusd=0 OR EXISTS(SELECT FROM public.collection_forfeited_jobs forfeited
              WHERE (forfeited.job_id,forfeited.miner_hotkey)=(j.job_id,j.miner_hotkey)) THEN 0
            WHEN j.deepline_key_id IS NULL THEN j.price_microusd
            WHEN j.reward_rate_bps IS DISTINCT FROM 15000 THEN NULL
            -- Only the generator component of a licensed combined target can
            -- cover the OpenRouter payer. Never borrow the tool payer's quote.
            ELSE least(j.price_microusd,ceil(bill.amount*j.reward_rate_bps/10000)) END AS target
     FROM recent j CROSS JOIN LATERAL (
       SELECT sum(r.cost_microusd) amount FROM public.collection_calls c
       LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
       WHERE c.job_id=j.job_id AND c.key_id=j.openrouter_key_id AND c.provider='openrouter'
       HAVING count(*)=count(r.cost_microusd) AND sum(r.cost_microusd)>0
     ) bill
     WHERE (SELECT count(*) FROM recent WHERE status IN ('failed','rejected') AND price_microusd=0)>=3
   )
   SELECT FROM priced WHERE target IS NOT NULL
   HAVING count(*) FILTER(WHERE status IN ('failed','rejected') AND target=0)>=3 AND sum(target)<sum(amount)
     AND ((array_agg(status IN ('failed','rejected') AND finished_at>statement_timestamp()-interval '5 minutes'
            ORDER BY finished_at DESC,job_id DESC))[1]
       OR EXISTS (
        SELECT FROM public.collection_jobs j JOIN public.collection_governed_jobs g USING(job_id)
        JOIN public.collection_keys payer ON payer.key_id=j.openrouter_key_id
        WHERE j.mode='live' AND j.status='running' AND (j.model,g.route)=(requested.model,requested.route)
          AND payer.provider='openrouter' AND payer.fingerprint=active.fingerprint))
 ) loss
 WHERE active.provider='openrouter' AND active.revoked_at IS NULL AND requested.model NOT LIKE '\_%';
$loss$;
ALTER FUNCTION public.collection_loss_limited_keys_v1(jsonb) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_loss_limited_keys_v1(jsonb)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

DO $patch$
DECLARE
 funds regprocedure:='public.collection_unpriced_route_funds_v1(jsonb)'::regprocedure;
 claim regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 fn regprocedure; definition text; attrs jsonb; marker text; replacement text;
BEGIN
 FOR fn,marker,replacement IN VALUES
  (funds,' ), by_model AS (SELECT model,jsonb_object_agg(account,true) accounts FROM incidents GROUP BY model)',
   $m$ UNION ALL SELECT bad.model,'key:'||bad.key_id::text FROM public.collection_loss_limited_keys_v1(routes) bad
      WHERE EXISTS (SELECT FROM public.collection_funding_candidates_v1(NULL) available
                    WHERE available.key_id=bad.key_id AND available.ceiling>0)
 ), by_model AS (SELECT model,jsonb_object_agg(account,true) accounts FROM incidents GROUP BY model)$m$),
  (funds,'NOT(h.bad ? g.account)', 'NOT(h.bad ? g.account OR h.bad ? (''key:''||g.key_id::text))'),
  -- When a key is held, keep each surviving grant's exact effective room using
  -- the same provider-clipped proof as the native payer selection.
  (funds,'SELECT g.key_id,coalesce(p.account,''key:''||g.key_id::text) account,g.priority,g.room available
  FROM public.collection_funding_grants_v1(NULL) g',
   'SELECT g.key_id,coalesce(p.account,''key:''||g.key_id::text) account,g.priority,
   least(public.collection_clipped_signed_room_v1(g.key_id,g.provider_room),g.provider_room) available
  FROM public.collection_funding_candidates_v1(NULL) g'),
  (claim,$m$FROM public.collection_ranked_research_keys_v1('openrouter',spending) ORDER BY$m$,
   $m$FROM public.collection_ranked_research_keys_v1('openrouter',spending) generator_key
       WHERE generator_key.key_id NOT IN (SELECT limited.key_id FROM public.collection_loss_limited_keys_v1(jsonb_build_object(generator,p_routes->>generator)) limited)
       ORDER BY$m$),
  (claim,'   chosen_deepline := enrollment.deepline_key_id;',
   $m$   IF EXISTS (SELECT FROM public.collection_loss_limited_keys_v1(jsonb_build_object(generator,p_routes->>generator)) limited
              WHERE limited.key_id=enrollment.openrouter_key_id) THEN RETURN NULL; END IF;
   chosen_deepline := enrollment.deepline_key_id;$m$)
 LOOP
   SELECT pg_get_functiondef(fn),to_jsonb(f)-'prosrc' INTO STRICT definition,attrs FROM pg_proc f
    WHERE f.oid=fn AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef;
   IF strpos(definition,replacement)>0 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(definition,marker))<>2 THEN RAISE EXCEPTION 'unexpected funding rule in %',fn; END IF;
   EXECUTE replace(definition,marker,replacement);
   IF (SELECT to_jsonb(f)-'prosrc' FROM pg_proc f WHERE f.oid=fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'funding authority changed'; END IF;
 END LOOP;
 IF NOT (SELECT had_create FROM pg_temp.outcome_834_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.outcome_834_acl)
 THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
