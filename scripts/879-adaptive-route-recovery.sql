-- Keep route discovery and serialized admission on the same recovery curve.
-- The first cooldown still admits one probe then one lane per paid success.
-- Repeated throttles require 2, 4, then 8 successes per additional lane.
-- Retry-After is a lower bound on the hold, never shortened here.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $patch$
DECLARE
 fn regprocedure; attrs jsonb; digest text; definition text; original text; installed text;
 prior_acl aclitem[]; had_create boolean;
 marker constant text:='proven)';
 replacement constant text:='proven) / CASE WHEN h.delay_seconds>=240 THEN 8 WHEN h.delay_seconds>=120 THEN 4 WHEN h.delay_seconds>=60 THEN 2 ELSE 1 END';
BEGIN
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE')
 INTO STRICT prior_acl,had_create FROM pg_namespace WHERE nspname='public';
 IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
 FOREACH fn IN ARRAY ARRAY[
  'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,
  'public.collection_routable_packs_v1(jsonb)'::regprocedure
 ] LOOP
  SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc',encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')
  INTO STRICT definition,attrs,digest FROM pg_proc p
  WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef
    AND p.proconfig=ARRAY['search_path=pg_catalog'];
  SELECT * INTO STRICT original,installed FROM (VALUES
    ('41215c40326fb96baf41e28d90e2f9101e811c4ed041c502d340600b848f0721','3acbdd99f0114b4acf7d6e56fc627a43074e8757e5c9fff2df04713bc8019c20'),
    ('a98e183dd2d1d22465e3bc15c17f6133bff13f4ab10c46ba96be852dddeec8bb','1f773b16300319fe4e5aa4453a123b5cdd49547784763f08ca7d43c84ff74ab6'),
    ('f19529c1bfd3e73ae7ba6c64166a447f2ffe689cc3b581f7e52feffb35d91286','19e48ce7ed07470b2498f4ac27b89890fe2f544559e88675ee439a56df052dc1')
  ) AS supported(before_hash,after_hash) WHERE digest IN(before_hash,after_hash);
  IF digest=installed THEN CONTINUE; END IF;
  IF cardinality(string_to_array(definition,marker))<>2 THEN
    RAISE EXCEPTION 'unexpected route recovery predicate';
  END IF;
  -- Count enough evidence even on four-lane pools at the slowest ramp.
  definition:=replace(definition,'LIMIT tier_count','LIMIT tier_count * 8');
  definition:=replace(definition,'LIMIT cap.tier','LIMIT cap.tier * 8');
  EXECUTE replace(definition,marker,replacement);
  IF NOT EXISTS(SELECT FROM pg_proc p WHERE p.oid=fn AND to_jsonb(p)-'prosrc'=attrs
     AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=installed)
  THEN RAISE EXCEPTION 'unexpected route admission source or authority'; END IF;
 END LOOP;
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
 THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
