-- The standing workers can drain released Factory draws using only spare
-- grants (rank 3, migration 788). No new grants, selections or calls here.
-- Reuse the operator for guarded windows and the existing visit for reserves.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $patch$
DECLARE
  fn regprocedure;
  definition text;
  original text;
  revised text;
  attrs jsonb;
  schema_acl aclitem[];
  had_create boolean;
BEGIN
  SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO STRICT schema_acl,had_create
    FROM pg_namespace WHERE nspname='public';
  IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;

  FOR fn,original,revised IN VALUES
    ('arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure,
     '231160ced36e2133c286e00a8ff62ee03d7769d166255ed7e9423f82b807ee53',
     'b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936'),
    ('public.collection_auto_refill_v1()'::regprocedure,
     'a2b9b489b54bee112c82161bdc3f6504419badc4a2088d1dfd86aad6db4ee691',
     'f3a52c3c1bb2b8f299d39a8fd401f52ae4ff306dccde5821d2bbd1f707897fb5')
  LOOP
    -- PG15/16 include the SQL text offset in the parsed default. Compare
    -- the complete rendered definition (including defaults) and all other attributes.
    SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc'-'proargdefaults' INTO STRICT definition,attrs
      FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole
        AND p.prosecdef AND p.proconfig=ARRAY['search_path=pg_catalog'];
    IF EXISTS (SELECT FROM pg_proc p WHERE p.oid=fn AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=revised)
    THEN CONTINUE; END IF;
    IF NOT EXISTS (SELECT FROM pg_proc p WHERE p.oid=fn AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=original)
    THEN RAISE EXCEPTION 'unexpected Factory queue predecessor in %',fn; END IF;

    IF fn='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure THEN
      definition:=replace(definition,$old$  has_selection boolean;$old$,$new$  has_selection boolean;
  target_rank smallint := 0;$new$);
      definition:=replace(definition,$old$  SELECT EXISTS(SELECT FROM public.collection_selected_slots) INTO has_selection;$old$,$new$  -- An approved guarded receipt stays on its ordinary release path. The
  -- four new Mini wording rosters predate the general Factory purpose tag.
  IF doc->>'scope' ~ '^base-skills-mini-fragment-(9|10|11|12)-a135-(0-2|2-10)$'
     OR EXISTS (SELECT FROM arena_ops.approved_scopes s WHERE s.scope_sha256=scope_hash
                AND (s.purpose LIKE 'factory: %' OR s.purpose LIKE 'auto-refill: factory %'))
  THEN target_rank:=3; END IF;

  SELECT EXISTS(SELECT FROM public.collection_selected_slots) INTO has_selection;$new$);
      definition:=replace(definition,$old$    FROM arena_ops.classify_registered_draws(doc) AS c;$old$,$new$    FROM (SELECT d.batch_id,d.slot,d.cap,
                 CASE WHEN target_rank=3 AND d.action='promote' THEN 'already_selected'
                      ELSE d.action END AS action
            FROM arena_ops.classify_registered_draws(doc) AS d) AS c;$new$);
      definition:=replace(definition,$old$SELECT batch_id,slot,0,cap FROM candidates$old$,$new$SELECT batch_id,slot,target_rank,cap FROM candidates$new$);
      definition:=replace(definition,$old$SET work_rank=0
        WHERE s.work_rank>0$old$,$new$SET work_rank=EXCLUDED.work_rank
        WHERE s.work_rank>EXCLUDED.work_rank$new$);
    ELSE
      definition:=replace(definition,$old$    -- Hints cannot see worker-local retirement. Report a long idle period, never spend on it.$old$,$new$    -- A full primary queue can still leave smaller grants unused. Only a
    -- separate background reserve may be added. A stall never authorizes a call.$new$);
      definition:=replace(definition,$old$  counts jsonb;$old$,$new$  counts jsonb;
  covered jsonb;$new$);
      definition:=replace(definition,$old$RETURN jsonb_build_object('status',CASE WHEN NOT leased$old$,$new$covered:=jsonb_build_object('status',CASE WHEN NOT leased$new$);
      definition:=replace(definition,$old$  END IF;

  FOR reserve IN$old$,$new$    IF covered->>'status'='stalled' OR NOT EXISTS (
      SELECT FROM arena_ops.approved_scopes s WHERE s.enabled AND s.purpose LIKE 'auto-refill: factory %'
    ) THEN RETURN covered; END IF;
  END IF;

  FOR reserve IN$new$);
      definition:=replace(definition,$old$WHERE s.enabled AND s.purpose LIKE 'auto-refill:%'$old$,$new$WHERE s.enabled AND s.purpose LIKE 'auto-refill:%'
       AND (covered IS NULL OR s.purpose LIKE 'auto-refill: factory %')$new$);
      definition:=replace(definition,$old$  RETURN jsonb_build_object('status','reserve_needed'$old$,$new$  IF covered IS NOT NULL THEN RETURN covered; END IF;
  RETURN jsonb_build_object('status','reserve_needed'$new$);
      definition:=replace(definition,$old$WHERE a.applied AND s.purpose LIKE 'auto-refill:%';$old$,$new$WHERE a.applied AND s.purpose LIKE 'auto-refill:%'
       AND s.purpose NOT LIKE 'auto-refill: factory %';$new$);
      definition:=replace(definition,$old$SELECT s.scope_sha256,r.receipt,s.slot_count,s.max_spend_microusd$old$,$new$SELECT s.scope_sha256,r.receipt,s.slot_count,s.max_spend_microusd,
           s.purpose LIKE 'auto-refill: factory %' AS background$new$);
      definition:=replace(definition,$old$ORDER BY s.purpose LIKE 'auto-refill: correction%' DESC,s.created_at,s.scope_sha256$old$,$new$ORDER BY background,s.purpose LIKE 'auto-refill: correction%' DESC,s.created_at,s.scope_sha256$new$);
      definition:=replace(definition,$old$    -- Require unheld qualification work before considering the entire receipt.$old$,$new$    -- Never fill qualification demand from background supply. Only ordinary
    -- Factory reserves opt in. Guarded rosters require the release operator.
    IF reserve.background THEN
      CONTINUE WHEN qualification_only OR coalesce(doc#>>'{scope,id}',doc->>'scope','') NOT LIKE 'factory-%';
      PERFORM 1 FROM arena_ops.approved_scopes s
       WHERE s.scope_sha256=reserve.scope_sha256 AND s.enabled AND s.purpose LIKE 'auto-refill: factory %'
         AND s.slot_count=reserve.slot_count AND s.max_spend_microusd=reserve.max_spend_microusd FOR SHARE;
      CONTINUE WHEN NOT FOUND;
    END IF;
    -- Require unheld qualification work before considering the entire receipt.$new$);
      definition:=replace(definition,$old$    SELECT coalesce(jsonb_agg(to_jsonb(c)),'[]'::jsonb) INTO classified$old$,$new$    -- At most one window waiting. Check under the same lock as claims.
    IF reserve.background AND EXISTS (
      SELECT FROM public.collection_selected_slots s WHERE s.work_rank=3
       AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE j.batch_id=s.batch_id AND j.slot=s.slot)
    ) THEN EXIT; END IF;
    SELECT coalesce(jsonb_agg(to_jsonb(c)),'[]'::jsonb) INTO classified$new$);
      definition:=replace(definition,$old$SELECT r.batch_id,r.slot,0,r.cap$old$,$new$SELECT r.batch_id,r.slot,CASE WHEN reserve.background THEN 3 ELSE 0 END,r.cap$new$);
    END IF;
    EXECUTE definition;
    IF pg_get_functiondef(fn) IS DISTINCT FROM definition OR NOT EXISTS (
       SELECT FROM pg_proc p WHERE p.oid=fn AND to_jsonb(p)-'prosrc'-'proargdefaults'=attrs
       AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=revised)
    THEN RAISE EXCEPTION 'Factory queue body or authority changed in %',fn; END IF;
  END LOOP;
  IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
  IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM schema_acl
  THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
