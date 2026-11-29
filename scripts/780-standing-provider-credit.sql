-- Verified OpenRouter funding for the existing standing allocator. No provider secret
-- is stored here. The existing grant and authenticated job lease are the only writers.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE credit_prior_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE public.collection_provider_credit (
 key_id uuid PRIMARY KEY REFERENCES public.collection_keys,
 checked_at timestamptz NOT NULL, observed_at timestamptz, account text,
 account_room bigint, key_room bigint, shared_room bigint,
 CHECK ((observed_at IS NULL AND account IS NULL AND account_room IS NULL AND key_room IS NULL AND shared_room IS NULL)
     OR (observed_at IS NOT NULL AND account IS NOT NULL AND account ~ '^[0-9a-f]{64}$'
         AND account_room IS NOT NULL AND account_room >=0 AND (key_room IS NULL OR key_room >=0) AND (shared_room IS NULL OR shared_room >=0)))
);
ALTER TABLE public.collection_provider_credit OWNER TO lab_arena_owner;
ALTER TABLE public.collection_provider_credit ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_provider_credit FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
CREATE INDEX collection_credit_account ON public.collection_provider_credit(account,observed_at DESC);

CREATE FUNCTION public.collection_save_credit_v1(p_key uuid,p_proof jsonb) RETURNS void
 LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE t timestamptz:=clock_timestamp(); observed timestamptz;
BEGIN
 IF p_proof IS NULL OR p_proof='null'::jsonb THEN
   -- A metadata outage cannot erase a recent verified balance or elevate a grant.
   INSERT INTO public.collection_provider_credit(key_id,checked_at) VALUES(p_key,t)
   ON CONFLICT(key_id) DO UPDATE SET checked_at=EXCLUDED.checked_at;
   RETURN;
 END IF;
 IF jsonb_typeof(p_proof) IS DISTINCT FROM 'object' OR NOT p_proof ?& ARRAY['account','account_room','key_room','observed_at']
    OR p_proof - ARRAY['account','account_room','key_room','shared_room','observed_at'] <> '{}'::jsonb
 THEN RAISE EXCEPTION 'invalid provider credit observation'; END IF;
 observed:=(p_proof->>'observed_at')::timestamptz;
 IF observed IS NULL OR observed<t-interval '2 minutes' OR observed>t+interval '5 seconds'
    OR (to_jsonb((p_proof->>'account_room')::bigint) IS DISTINCT FROM p_proof->'account_room')
    OR (p_proof->'key_room'<>'null'::jsonb AND to_jsonb((p_proof->>'key_room')::bigint) IS DISTINCT FROM p_proof->'key_room')
    OR (p_proof ? 'shared_room' AND p_proof->'shared_room'<>'null'::jsonb AND to_jsonb((p_proof->>'shared_room')::bigint) IS DISTINCT FROM p_proof->'shared_room')
 THEN RAISE EXCEPTION 'invalid provider credit value'; END IF;
 INSERT INTO public.collection_provider_credit(key_id,checked_at,observed_at,account,account_room,key_room,shared_room)
 VALUES(p_key,t,least(observed,t),p_proof->>'account',(p_proof->>'account_room')::bigint,(p_proof->>'key_room')::bigint,(p_proof->>'shared_room')::bigint)
 ON CONFLICT(key_id) DO UPDATE SET checked_at=EXCLUDED.checked_at,observed_at=EXCLUDED.observed_at,
       account=EXCLUDED.account,account_room=EXCLUDED.account_room,key_room=EXCLUDED.key_room,shared_room=EXCLUDED.shared_room
 WHERE public.collection_provider_credit.observed_at IS NULL
    OR public.collection_provider_credit.observed_at <= EXCLUDED.observed_at;
END $$;

CREATE FUNCTION public.collection_observe_job_credit_v1(p_job uuid,p_token_hash text,p_proof jsonb) RETURNS boolean
 LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $$
DECLARE k uuid;
BEGIN
 SELECT j.openrouter_key_id INTO k FROM public.collection_jobs j JOIN public.collection_keys credit ON credit.key_id=j.openrouter_key_id
 WHERE j.job_id=p_job AND j.lease_token_hash=p_token_hash AND j.status='running' AND j.mode='live'
   AND j.batch_id LIKE 'pool-%' AND j.lease_expires_at>statement_timestamp() AND credit.revoked_at IS NULL;
 IF NOT FOUND THEN RETURN false; END IF;
 PERFORM public.collection_save_credit_v1(k,p_proof);
 RETURN true;
END $$;

-- A funded but unfinished lease still holds its whole ceiling. Count an older
-- unresolved call even when its origin job has already stopped. If a job straddled
-- the observation, conservatively hold its full terminal bill until the next read.
CREATE FUNCTION public.collection_credit_debits_v1(p_keys uuid[],at_time timestamptz) RETURNS bigint
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT coalesce(sum(greatest(used,held)),0)::bigint FROM (
   SELECT j.job_id,coalesce(sum(CASE WHEN j.finished_at>=at_time OR j.status='running' OR r.cost_microusd IS NULL
                               THEN coalesce(r.cost_microusd,c.reserved_microusd) ELSE 0 END),0) used,
       CASE WHEN j.status='running' AND active_key.revoked_at IS NULL AND j.lease_expires_at>statement_timestamp() THEN j.budget_microusd ELSE 0 END held
   FROM public.collection_jobs j JOIN public.collection_keys active_key ON active_key.key_id=j.openrouter_key_id
   LEFT JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id=j.openrouter_key_id
   LEFT JOIN public.collection_call_receipts r ON r.job_id=c.job_id AND r.request_id=c.request_id
   WHERE j.openrouter_key_id IN (
     SELECT historic.key_id FROM public.collection_keys enrolled JOIN public.collection_keys historic
     ON historic.provider=enrolled.provider AND historic.fingerprint=enrolled.fingerprint
     WHERE enrolled.key_id=ANY(p_keys)
   )
   -- A standing acceptance requires every generator receipt to have settled.
   -- Its completed historical bill is already reflected in a later provider read.
   AND (j.status<>'accepted' OR j.batch_id NOT LIKE 'pool-%' OR j.finished_at>=at_time)
   GROUP BY j.job_id,active_key.revoked_at
 ) exposure
$$;

-- Resolve each shared account once per selection, irrespective of how many keys
-- or hotkeys it supplies. A stale/unsupported observation confers zero rank.
CREATE FUNCTION public.collection_provider_rooms_v1() RETURNS TABLE(key_id uuid,provider_room bigint)
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
 WITH latest AS MATERIALIZED (
   SELECT DISTINCT ON (account) account,observed_at,account_room
   FROM public.collection_provider_credit WHERE observed_at>statement_timestamp()-interval '15 minutes'
   ORDER BY account,observed_at DESC,key_id
 ), wallets AS MATERIALIZED (
   SELECT l.account,l.account_room-public.collection_credit_debits_v1(array_agg(k.key_id),l.observed_at) remaining,
        CASE WHEN count(*) FILTER(WHERE k.shared_room IS NOT NULL AND k.observed_at>statement_timestamp()-interval '15 minutes')>0
             THEN public.collection_credit_debits_v1(array_agg(k.key_id),
                    min(k.observed_at) FILTER(WHERE k.shared_room IS NOT NULL AND k.observed_at>statement_timestamp()-interval '15 minutes')) END shared_debit
   FROM latest l JOIN public.collection_provider_credit k ON k.account=l.account GROUP BY l.account,l.account_room,l.observed_at
 )
 SELECT k.key_id,greatest(0,least(w.remaining,
       CASE WHEN k.shared_room IS NOT NULL THEN k.shared_room-w.shared_debit END,
       CASE WHEN k.key_room IS NOT NULL THEN k.key_room-public.collection_credit_debits_v1(ARRAY[k.key_id],k.observed_at) END))::bigint
 FROM public.collection_provider_credit k JOIN wallets w ON w.account=k.account
 WHERE k.observed_at>statement_timestamp()-interval '15 minutes'
$$;

CREATE FUNCTION pg_temp.credit_patch(f regprocedure,old_sql text,new_sql text) RETURNS void
 LANGUAGE plpgsql AS $$
DECLARE body text; saved jsonb; defaults text;
BEGIN
 -- Some PostgreSQL versions retain source offsets in the default expression tree.
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-ARRAY['prosrc','proargdefaults'],pg_get_expr(p.proargdefaults,0)
 INTO STRICT body,saved,defaults FROM pg_proc p
 WHERE p.oid=f AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(body,old_sql))<>2 THEN RAISE EXCEPTION '780 unexpected predecessor: %',f; END IF;
 EXECUTE replace(body,old_sql,new_sql);
 IF (SELECT to_jsonb(p)-ARRAY['prosrc','proargdefaults'] FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM saved
    OR (SELECT pg_get_expr(p.proargdefaults,0) FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM defaults
 THEN RAISE EXCEPTION '780 changed function authority or defaults: %',f; END IF;
END $$;

DO $migration$
DECLARE reg regprocedure:='public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
 claim regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 funds regprocedure:='public.collection_pool_fundable_v1(integer)'::regprocedure;
 cred regprocedure:='public.collection_credential_v1(uuid,text,text)'::regprocedure;
 marker text; f regprocedure;
BEGIN
 marker:=$part$ RETURN jsonb_build_object('status','enrolled','registration_id',p_id);$part$;
 PERFORM pg_temp.credit_patch(reg,marker,$part$ IF p_mode='live' AND p_consent#>>'{body,task_scope}'='sales_sandbox' AND p_openrouter ? 'provider_credit' THEN
   PERFORM public.collection_save_credit_v1((p_openrouter->>'key_id')::uuid,p_openrouter->'provider_credit');
 END IF;
$part$||marker);

 marker:=$part$'submission_id',k.submission_id,'ciphertext_b64',k.ciphertext_b64)$part$;
 PERFORM pg_temp.credit_patch(cred,marker,marker||$part$ || CASE WHEN p_provider='openrouter' AND j.mode='live' AND j.batch_id LIKE 'pool-%'
   AND NOT EXISTS(SELECT FROM public.collection_provider_credit balance WHERE balance.key_id=k.key_id AND balance.checked_at>statement_timestamp()-interval '5 minutes')
   THEN '{"credit_due":true}'::jsonb ELSE '{}'::jsonb END$part$);

 marker:='CROSS JOIN LATERAL (SELECT public.collection_pool_available_v1(o.key_id,NULL) AS available OFFSET 0) capacity';
 PERFORM pg_temp.credit_patch(claim,marker,marker||'
   LEFT JOIN public.collection_provider_rooms_v1() balance ON balance.key_id=o.key_id');
 PERFORM pg_temp.credit_patch(claim,'AND capacity.available>=spending',
   'AND capacity.available>=spending AND (balance.provider_room IS NULL OR balance.provider_room>=spending)');
 PERFORM pg_temp.credit_patch(claim,'DESC,capacity.available DESC,r.created_at',
   'DESC,CASE WHEN balance.provider_room IS NULL THEN 0 ELSE least(capacity.available,balance.provider_room) END DESC,r.created_at');

 -- Use the same verified bounds when choosing a payable model and when launching workers.
 marker:='JOIN public.collection_keys k USING(registration_id)';
 PERFORM pg_temp.credit_patch(funds,marker,marker||' LEFT JOIN public.collection_provider_rooms_v1() balance ON balance.key_id=k.key_id');
 PERFORM pg_temp.credit_patch(funds,'max(public.collection_pool_available_v1(k.key_id,NULL))',
   'max(least(public.collection_pool_available_v1(k.key_id,NULL),balance.provider_room))');
 FOREACH f IN ARRAY ARRAY['public.collection_save_credit_v1(uuid,jsonb)'::regprocedure,
   'public.collection_observe_job_credit_v1(uuid,text,jsonb)'::regprocedure,'public.collection_credit_debits_v1(uuid[],timestamptz)'::regprocedure,
   'public.collection_provider_rooms_v1()'::regprocedure] LOOP
   EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',f);
   EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC,anon,authenticated,service_role,lab_arena_service',f);
 END LOOP;
 GRANT EXECUTE ON FUNCTION public.collection_observe_job_credit_v1(uuid,text,jsonb) TO lab_arena_service;
 IF NOT (SELECT had_create FROM pg_temp.credit_prior_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.credit_prior_acl)
 THEN RAISE EXCEPTION '780 changed existing schema privileges'; END IF;
END $migration$;
NOTIFY pgrst,'reload schema';
COMMIT;
