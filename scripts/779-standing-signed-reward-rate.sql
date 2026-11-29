-- Lower the advertised rate prospectively. Preserve every signed 150% grant and
-- each existing assignment, including outstanding leases and delayed settlements.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_pool_registration',0));
CREATE TEMP TABLE rate_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $rate$
DECLARE
 old_terms text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 high_terms text:='sha256:29c76e6f5d945c6e68821a331423395a3445d37c2f9d8943dab79433e8b608bc';
 new_terms text:='sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d';
 claim regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 guard regprocedure:='public.collection_approved_job_price_v1()'::regprocedure;
 reg regprocedure:='public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
 fn regprocedure; body text; prior jsonb; marker text; replacement text; constraint_name name;
BEGIN
 IF public.collection_pool_reward_rate_bps_v1()<>15000 THEN RAISE EXCEPTION 'unexpected current rate'; END IF;
 SELECT conname INTO STRICT constraint_name FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
 AND contype='c' AND pg_get_constraintdef(oid) LIKE '%reward_rate_bps = 15000%';
 EXECUTE format('ALTER TABLE public.collection_jobs DROP CONSTRAINT %I',constraint_name);
 ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_standing_job_rate CHECK (
 reward_rate_bps IS NULL OR (mode='live' AND batch_id ~ '^pool-[a-f0-9]{64}$' AND reward_rate_bps IN (13000,15000)));

 FOR fn IN SELECT unnest(ARRAY[reg,claim,guard]) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,prior FROM pg_proc p
   WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
  IF fn=reg THEN marker:=quote_literal(high_terms); replacement:=quote_literal(new_terms);
  ELSE marker:=format('IN (%L,%L)',old_terms,high_terms); replacement:=format('IN (%L,%L,%L)',old_terms,high_terms,new_terms);
  END IF;
  IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected grant selector on %',fn; END IF;
  body:=replace(body,marker,replacement);
  IF fn=guard THEN
    marker:='NEW.reward_rate_bps:=public.collection_pool_reward_rate_bps_v1();';
    replacement:=format('SELECT CASE WHEN r.consent#>>''{body,terms_sha256}''=%L THEN 15000 ELSE public.collection_pool_reward_rate_bps_v1() END INTO STRICT NEW.reward_rate_bps FROM public.collection_registrations r WHERE r.registration_id=NEW.registration_id;',high_terms);
  ELSIF fn=claim THEN
    -- The slot preview precedes selection of the actual funding key. Reserve for
    -- the largest payable rate while any grandfathered agreement is active.
    marker:='/public.collection_pool_reward_rate_bps_v1())::bigint);';
    replacement:=format('/(CASE WHEN EXISTS (SELECT FROM public.collection_registrations r WHERE r.mode=''live'' AND r.revoked_at IS NULL AND r.consent#>>''{body,terms_sha256}''=%L) THEN 15000 ELSE public.collection_pool_reward_rate_bps_v1() END))::bigint);',high_terms);
  END IF;
  IF fn<>reg THEN
   IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected rate on %',fn; END IF;
   body:=replace(body,marker,replacement);
  END IF;
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM prior THEN RAISE EXCEPTION 'rate migration changed function authority'; END IF;
 END LOOP;
END $rate$;
CREATE OR REPLACE FUNCTION public.collection_pool_reward_rate_bps_v1() RETURNS integer
 LANGUAGE sql STABLE SET search_path=pg_catalog AS $$ SELECT 13000 $$;
DO $$ BEGIN
 IF NOT (SELECT had_create FROM pg_temp.rate_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.rate_acl) THEN RAISE EXCEPTION 'unexpected schema privileges'; END IF;
END $$;
NOTIFY pgrst,'reload schema';
COMMIT;
