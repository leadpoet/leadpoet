-- Restore 150% for future standing assignments and newly signed enrollments.
-- Existing job rates, signed grants, charges and finalized rewards are untouched.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_pool_registration',0));

DO $rate$
DECLARE
 reg regprocedure := 'public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)'::regprocedure;
 rate regprocedure := 'public.collection_pool_reward_rate_bps_v1()'::regprocedure;
 fn regprocedure; body text; prior jsonb; before_text text; after_text text;
 low_terms text := 'sha256:ad3c7fc141272eb55170f846c3d1437d11e407be7335614df00b9b4233ae554d';
 high_terms text := 'sha256:29c76e6f5d945c6e68821a331423395a3445d37c2f9d8943dab79433e8b608bc';
BEGIN
 IF public.collection_pool_reward_rate_bps_v1() NOT IN (13000,15000) THEN
   RAISE EXCEPTION '795 unexpected current standing reward rate';
 END IF;
 FOREACH fn IN ARRAY ARRAY[reg,rate] LOOP
   SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,prior
   FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
   IF fn=reg THEN
     before_text:=quote_literal(low_terms); after_text:=quote_literal(high_terms);
   ELSE
     before_text:='SELECT 13000'; after_text:='SELECT 15000';
   END IF;
   IF cardinality(string_to_array(body,before_text))=2 AND strpos(body,after_text)=0 THEN
     EXECUTE replace(body,before_text,after_text);
   ELSIF strpos(body,before_text)=0 AND cardinality(string_to_array(body,after_text))=2 THEN
     NULL; -- Exact already-applied state supports a lost migration response.
   ELSE
     RAISE EXCEPTION '795 unexpected predecessor for %',fn;
   END IF;
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM prior THEN
     RAISE EXCEPTION '795 changed function authority for %',fn;
   END IF;
 END LOOP;
END $rate$;
NOTIFY pgrst,'reload schema';
COMMIT;
