-- Preserve the 882 refill contract while accounting for qualification separately.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
DO $patch$
DECLARE
  fn regprocedure := 'public.collection_auto_refill_v1()'::regprocedure;
  definition text;
  attrs jsonb;
  source_hash text;
  installed constant text := 'c0656f8484f99b19693f60efba64f6c83ac47491942c4489e83368d43746b722';
  prior_acl aclitem[];
  had_create boolean;
BEGIN
  SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc',encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')
    INTO STRICT definition,attrs,source_hash FROM pg_proc p
    WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef
      AND p.proconfig=ARRAY['search_path=pg_catalog'];
  IF source_hash=installed THEN RETURN; END IF;
  IF source_hash<>'8a7071377eb58d17a1f56cecff59b2516d6374f892c2cb23a28fae889861fcfa' THEN RAISE EXCEPTION 'unexpected refill definition'; END IF;
  SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE')
    INTO STRICT prior_acl,had_create FROM pg_namespace WHERE nspname='public';
  IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
  definition:=replace(definition,$old$  ready bigint;$old$,$new$  ready bigint;
  available bigint[];
  qualification_only boolean := false;$new$);
  definition:=replace(definition,$old$(SELECT count(*) FROM public.collection_selected_slots s$old$,$new$(SELECT ARRAY[count(*),count(*) FILTER (
                    WHERE lower(b.scenario_ids->>s.slot::integer) LIKE 'p8-%')]
            FROM public.collection_selected_slots s$new$);
  definition:=replace(definition,$old$INTO lanes,rate,starts,ready,enabled,funds,leased;$old$,$new$INTO lanes,rate,starts,available,enabled,funds,leased;
  ready := available[1];$new$);
  definition:=replace(definition,$old$  IF ready>=goal THEN$old$,$new$  -- Count a single wave of qualification separately from regression work.
  -- Allow at most one extra intact window per half hour of actual demand.
  IF ready>=goal AND available[2]<lanes AND starts>0 THEN
    SELECT NOT EXISTS (
      SELECT FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
       WHERE a.applied AND s.purpose LIKE 'auto-refill:%'
         AND a.created_at>=statement_timestamp()-interval '30 minutes'
    ) AND EXISTS (
      SELECT FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
       WHERE j.mode='live' AND j.network='finney' AND j.netuid=71 AND j.batch_id LIKE 'pool-%'
         AND j.created_at>=statement_timestamp()-interval '4 hours'
         AND j.created_at>coalesce((
           SELECT max(a.created_at) FROM arena_ops.priority_audit a
           JOIN arena_ops.approved_scopes s USING(scope_sha256)
           WHERE a.applied AND s.purpose LIKE 'auto-refill:%'
         ),'-infinity'::timestamptz)
         AND lower(b.scenario_ids->>j.slot::integer) LIKE 'p8-%'
    ) INTO qualification_only;
  END IF;
  IF ready>=goal AND NOT qualification_only THEN$new$);
  definition:=replace(definition,$old$    -- The queue operator's apply lock: no claim can take a slot mid-write.$old$,$new$    -- Require unheld qualification work before considering the entire receipt.
    CONTINUE WHEN qualification_only AND NOT EXISTS (
      SELECT FROM jsonb_array_elements(doc->'slots') AS item
       WHERE lower(item->>2) LIKE 'p8-%'
         AND (item->>3) IS DISTINCT FROM public.collection_unavailable_flash_v1()
         AND NOT EXISTS (SELECT FROM public.collection_route_backoff h
                          WHERE h.model=item->>3 AND h.unavailable_until>statement_timestamp())
    );
    -- The queue operator's apply lock: no claim can take a slot mid-write.$new$);

  EXECUTE definition;
  IF NOT EXISTS(SELECT FROM pg_proc p WHERE p.oid=fn AND to_jsonb(p)-'prosrc'=attrs
     AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=installed)
  THEN RAISE EXCEPTION 'unexpected refill source or authority'; END IF;
  IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
  IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
  THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
