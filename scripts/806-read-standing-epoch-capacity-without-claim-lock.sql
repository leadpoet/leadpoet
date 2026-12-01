-- A NULL valuation reads the last committed epoch and cannot create a liability.
-- Claims and valuation updates still serialize and recheck the same global limits.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
 fn regprocedure:='public.collection_epoch_capacity_v1(bigint,bigint,text,jsonb)'::regprocedure;
 before_hash constant text:='547bc964640bebe2a32e32a08d8a067334a9bcaacff97eb47d84efe554ee3c09';
 after_hash constant text:='79672b0fc758ff07bcd307a756c31ac2efe7d66b2f81bdc2d9f9b90d5553c2b6';
 body text; definition text; attributes jsonb;
BEGIN
 SELECT prosrc,pg_get_functiondef(fn),to_jsonb(p)-'prosrc'
 INTO STRICT body,definition,attributes FROM pg_proc p
 WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF encode(sha256(convert_to(body,'UTF8')),'hex')=after_hash THEN RETURN; END IF;
 IF encode(sha256(convert_to(body,'UTF8')),'hex')<>before_hash THEN
  RAISE EXCEPTION 'unexpected standing capacity function';
 END IF;
 EXECUTE replace(definition,
  $old$ PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));$old$,
  $new$ IF p_valuation IS NOT NULL THEN
  PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 END IF;$new$);
 IF NOT EXISTS (SELECT FROM pg_proc p WHERE p.oid=fn AND to_jsonb(p)-'prosrc'=attributes
       AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=after_hash) THEN
  RAISE EXCEPTION 'standing capacity definition or permissions changed unexpectedly';
 END IF;
END
$migration$;
COMMIT;
