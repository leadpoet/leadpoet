-- A miner hotkey with an open stored-prompt finding (migration 815) forfeits
-- every collection reward that is not yet in a signed epoch state.
--
-- An accepted live run is quoted once, in the epoch after it was accepted
-- (migration 721). Until that epoch's state is signed the quote is only a
-- promise. This script withdraws the promise:
--
--  * collection_reward_quotes_v1 leaves out the accepted runs of a hotkey with
--    an open finding while the epoch has no signed state.
--  * collection_reward_state_guard_v1, which already checks a new state
--    against those quotes under the epoch lock, first records each run it
--    leaves out in collection_forfeited_jobs. After the state exists the quotes
--    leave out exactly those recorded runs, so a closed epoch always recomputes
--    to what was signed, whatever is found or cleared later.
--  * collection_reward_statement_v1 shows the miner the same amounts.
--
-- What stays: a state that is already signed, and every emission already paid
-- under one. Accepted runs, bills, findings and clearances are not changed. A
-- finding cleared before the epoch is signed forfeits nothing. One cleared
-- afterwards does not restore a recorded forfeit: the epoch is closed.
--
-- The same open findings are the subnet's ban list. collection_logging_banned_hotkeys_v1
-- gives the gateway the banned hotkeys, which it adds to the operator's ban
-- file (Arena submissions, collection enrollment) and keeps out of tool-market
-- key registration, asks and the book.
--
-- The forfeited share is not paid to the hotkey and is not shared out by a new
-- rule. The epoch's signed quotes are smaller and the existing weight rule
-- applies to them: what is left burns, unless the epoch's quotes exceed its
-- emission (the others' pro-rata shares rise) or tool-market debt takes the
-- residual.
--
-- A finding cannot be cleared faster than a reviewed migration, and an epoch
-- is about 72 minutes, so in practice a forfeit is final. This ledger has no
-- way to restore one: whether to compensate a miner forfeited on a finding
-- later judged wrong is an operator decision outside it.
BEGIN;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
CREATE TEMP TABLE forfeit817_schema ON COMMIT DROP AS
  SELECT nspacl, pg_catalog.has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
  FROM pg_catalog.pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE IF NOT EXISTS public.collection_forfeited_jobs (
 job_id uuid PRIMARY KEY REFERENCES public.collection_jobs,
 miner_hotkey text NOT NULL,
 epoch bigint NOT NULL CHECK(epoch>0),
 price_microusd bigint NOT NULL CHECK(price_microusd>=0),
 forfeited_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
ALTER TABLE public.collection_forfeited_jobs OWNER TO lab_arena_owner;
ALTER TABLE public.collection_forfeited_jobs ENABLE ROW LEVEL SECURITY;
CREATE OR REPLACE TRIGGER collection_forfeited_jobs_immutable BEFORE UPDATE OR DELETE
 ON public.collection_forfeited_jobs FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();

-- True while the hotkey itself has a finding nobody cleared. The enrollment bar
-- of migration 815 is wider (owner and key); rewards follow the hotkey that
-- earned them.
CREATE OR REPLACE FUNCTION public.collection_logging_banned_v1(p_hotkey text)
 RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $banned817$
 SELECT EXISTS(SELECT FROM public.collection_logging_findings f
  WHERE f.miner_hotkey=p_hotkey
  AND NOT EXISTS(SELECT FROM public.collection_logging_clearances c
   WHERE c.job_id=f.job_id AND c.request_id=f.request_id))
$banned817$;

-- The gateway's ban list: every hotkey with an open finding.
CREATE OR REPLACE FUNCTION public.collection_logging_banned_hotkeys_v1()
 RETURNS jsonb LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $list817$
 SELECT coalesce(jsonb_agg(DISTINCT f.miner_hotkey),'[]'::jsonb) FROM public.collection_logging_findings f
 WHERE NOT EXISTS(SELECT FROM public.collection_logging_clearances c
  WHERE c.job_id=f.job_id AND c.request_id=f.request_id)
$list817$;

-- Same result shape and job-set digest as migration 721, over the runs that
-- are still owed.
CREATE OR REPLACE FUNCTION public.collection_reward_quotes_v1(p_epoch bigint) RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $quotes817$
 WITH signed AS MATERIALIZED (
  SELECT EXISTS(SELECT FROM public.lab_arena_accepted_weight_states
   WHERE network='finney' AND netuid=71 AND epoch=p_epoch) AS closed
 ), banned AS MATERIALIZED (
  SELECT DISTINCT f.miner_hotkey FROM public.collection_logging_findings f, signed
  WHERE NOT signed.closed
  AND NOT EXISTS(SELECT FROM public.collection_logging_clearances c
   WHERE c.job_id=f.job_id AND c.request_id=f.request_id)
 ), earned AS MATERIALIZED (
  SELECT j.job_id, j.miner_hotkey, j.price_microusd, j.artifact_sha256
  FROM public.collection_jobs j
  WHERE j.network='finney' AND j.netuid=71 AND j.status='accepted' AND j.mode='live' AND j.accepted_epoch=p_epoch-1
  AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x WHERE x.job_id=j.job_id)
  AND NOT EXISTS(SELECT FROM banned b WHERE b.miner_hotkey=j.miner_hotkey)
 ), totals AS (
  SELECT miner_hotkey,sum(price_microusd) amount FROM earned GROUP BY miner_hotkey
 )
 SELECT jsonb_build_object('schema_version','leadpoet.collection.fixed_run_quotes.v1',
  'source_epoch',p_epoch-1,'job_count',count(*),
  'quotes_microusd',coalesce((SELECT jsonb_object_agg(miner_hotkey,amount) FROM totals),'{}'::jsonb),
  'job_set_sha256',encode(sha256(convert_to(coalesce(string_agg(
    concat_ws('|',job_id,miner_hotkey,price_microusd,artifact_sha256),E'\n' ORDER BY job_id),''),'UTF8')),'hex'))
 FROM earned
$quotes817$;

-- The miner's own statement: a forfeited run is no longer a quote.
CREATE OR REPLACE FUNCTION public.collection_reward_statement_v1(p_hotkey text) RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $statement817$
 WITH recent AS (
  SELECT j.accepted_epoch+1 epoch,sum(j.price_microusd) quote
  FROM public.collection_jobs j WHERE j.mode='live' AND j.status='accepted' AND j.miner_hotkey=p_hotkey
  AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x WHERE x.job_id=j.job_id)
  AND (NOT public.collection_logging_banned_v1(p_hotkey)
   OR EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w
    WHERE w.network='finney' AND w.netuid=71 AND w.epoch=j.accepted_epoch+1))
  GROUP BY j.accepted_epoch ORDER BY j.accepted_epoch DESC LIMIT 100
 ), states AS (
  SELECT recent.*,w.state_hash,w.state_doc->'reward_basis' basis
  FROM recent LEFT JOIN public.lab_arena_accepted_weight_states w ON
    w.network='finney' AND w.netuid=71 AND w.epoch=recent.epoch
 ), amounts AS (
  SELECT *, (basis->'valuation'->>'emission_microusd')::numeric budget,
     (SELECT sum(value::numeric) FROM jsonb_each_text(basis->'quotes_microusd')) total
  FROM states
 )
 SELECT coalesce(jsonb_agg(jsonb_build_object(
  'epoch',epoch,'quote_microusd',quote,'state_hash',state_hash,
  'emission_microusd',budget,'total_quote_microusd',total,
  'target_microusd',CASE WHEN budget IS NULL THEN NULL ELSE floor(quote*budget/greatest(budget,total)) END
 ) ORDER BY epoch DESC),'[]') FROM amounts
$statement817$;

-- Record the forfeits inside the state's own insert, under the epoch lock it
-- already holds and the lock a finding takes, so the recorded runs are exactly
-- the ones the quotes leave out. A second insert for a signed epoch records
-- nothing. Every other check of the guard, its owner and its ACL are kept.
DO $guard817$
DECLARE
 fn regprocedure := 'public.collection_reward_state_guard_v1()'::regprocedure;
 definition text; prior jsonb;
 marker constant text := ' expected := public.collection_reward_quotes_v1(NEW.epoch);';
 record constant text := $record$ PERFORM pg_advisory_xact_lock_shared(hashtextextended('collection_logging_findings',0));
 IF NOT EXISTS(SELECT FROM public.lab_arena_accepted_weight_states
   WHERE network='finney' AND netuid=71 AND epoch=NEW.epoch) THEN
  INSERT INTO public.collection_forfeited_jobs(job_id,miner_hotkey,epoch,price_microusd)
  SELECT j.job_id,j.miner_hotkey,NEW.epoch,j.price_microusd FROM public.collection_jobs j
  WHERE j.network='finney' AND j.netuid=71 AND j.status='accepted' AND j.mode='live' AND j.accepted_epoch=NEW.epoch-1
  AND public.collection_logging_banned_v1(j.miner_hotkey)
  ON CONFLICT DO NOTHING;
 END IF;
$record$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT definition,prior
 FROM pg_proc p WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF position(record || marker IN definition)=0 THEN
   IF cardinality(string_to_array(definition,marker))<>2 THEN RAISE EXCEPTION '817 unexpected state guard'; END IF;
   EXECUTE replace(definition,marker,record || marker);
 END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM prior THEN
   RAISE EXCEPTION '817 changed state guard authority';
 END IF;
END $guard817$;

ALTER FUNCTION public.collection_logging_banned_v1(text) OWNER TO lab_arena_owner;
ALTER FUNCTION public.collection_logging_banned_hotkeys_v1() OWNER TO lab_arena_owner;

-- The public contributors page (migration 757) shows the same amounts as the
-- miner's statement: a forfeited run is not an earned quote. Its funded-run
-- count, owner and ACL are kept.
DO $public817$
DECLARE
 fn regprocedure := to_regprocedure('public.collection_public_miners_v1(text)');
 definition text; prior jsonb;
 columns constant text := 'SELECT j.miner_hotkey,j.status,j.price_microusd,j.accepted_epoch,';
 accepted constant text := $accepted$FROM jobs WHERE status='accepted' GROUP BY miner_hotkey,accepted_epoch$accepted$;
 owed constant text := $owed$FROM jobs WHERE status='accepted'
    AND NOT EXISTS(SELECT FROM public.collection_forfeited_jobs x WHERE x.job_id=jobs.job_id)
    AND (NOT public.collection_logging_banned_v1(jobs.miner_hotkey)
     OR EXISTS(SELECT FROM public.lab_arena_accepted_weight_states w
      WHERE w.network='finney' AND w.netuid=71 AND w.epoch=jobs.accepted_epoch+1))
   GROUP BY miner_hotkey,accepted_epoch$owed$;
BEGIN
 IF fn IS NULL THEN RETURN; END IF;  -- a database without the public page
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT definition,prior
 FROM pg_proc p WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF position(owed IN definition)=0 THEN
   IF cardinality(string_to_array(definition,columns))<>2 OR cardinality(string_to_array(definition,accepted))<>2 THEN
     RAISE EXCEPTION '817 unexpected public miners page';
   END IF;
   EXECUTE replace(replace(definition,columns,columns || 'j.job_id,'),accepted,owed);
 END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM prior THEN
   RAISE EXCEPTION '817 changed public miners page authority';
 END IF;
END $public817$;

-- The new table and helper are the owner's alone, and the service may read the
-- ban list. The two replaced RPCs keep the grants they had: CREATE OR REPLACE
-- does not touch an existing ACL.
DO $forfeit_acl817$
DECLARE
  target text; grantee text; expected text;
  functions CONSTANT text[] := ARRAY['public.collection_logging_banned_v1(text)',
                                     'public.collection_logging_banned_hotkeys_v1()'];
BEGIN
  FOR grantee IN
    SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
    FROM pg_catalog.pg_class c, aclexplode(coalesce(c.relacl,acldefault('r',c.relowner))) a
    WHERE c.oid='public.collection_forfeited_jobs'::regclass AND a.grantee<>c.relowner
  LOOP
    EXECUTE format('REVOKE ALL ON TABLE public.collection_forfeited_jobs FROM %s', grantee);
  END LOOP;
  IF EXISTS (SELECT 1 FROM pg_catalog.pg_class c, aclexplode(c.relacl) AS a
             WHERE c.oid='public.collection_forfeited_jobs'::regclass AND a.grantee<>c.relowner) THEN
    RAISE EXCEPTION 'collection forfeit817 table privileges differ' USING ERRCODE='55000';
  END IF;
  FOREACH target IN ARRAY functions LOOP
    FOR grantee IN
      SELECT DISTINCT CASE WHEN a.grantee=0 THEN 'PUBLIC' ELSE quote_ident(pg_get_userbyid(a.grantee)) END
      FROM pg_catalog.pg_proc p, aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
      WHERE p.oid=target::regprocedure AND a.grantee<>p.proowner
    LOOP
      EXECUTE format('REVOKE ALL ON FUNCTION %s FROM %s', target, grantee);
    END LOOP;
    expected := '{lab_arena_owner=X/lab_arena_owner}';
    IF target=functions[2] THEN
      EXECUTE format('GRANT EXECUTE ON FUNCTION %s TO lab_arena_service', target);
      expected := '{lab_arena_owner=X/lab_arena_owner,lab_arena_service=X/lab_arena_owner}';
    END IF;
    IF (SELECT p.proacl::text FROM pg_catalog.pg_proc p WHERE p.oid=target::regprocedure)
       IS DISTINCT FROM expected THEN
      RAISE EXCEPTION 'collection forfeit817 function privileges differ' USING ERRCODE='55000';
    END IF;
  END LOOP;
  IF NOT (SELECT had_create FROM pg_temp.forfeit817_schema) THEN
    REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
  END IF;
  IF (SELECT nspacl FROM pg_catalog.pg_namespace WHERE nspname='public')
     IS DISTINCT FROM (SELECT nspacl FROM pg_temp.forfeit817_schema) THEN
    RAISE EXCEPTION 'collection forfeit817 schema ACL changed' USING ERRCODE='55000';
  END IF;
END;
$forfeit_acl817$;
NOTIFY pgrst, 'reload schema';
COMMIT;
