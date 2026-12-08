-- Preserve the 883 refill contract while accounting for qualification separately.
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
  installed constant text := '87987cece45feea9a0a3987a916fed9b1c3e5862b4320bd33f510327f90ece20';
  prior_acl aclitem[];
  had_create boolean;
BEGIN
  SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc',encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')
    INTO STRICT definition,attrs,source_hash FROM pg_proc p
    WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef
      AND p.proconfig=ARRAY['search_path=pg_catalog'];
  IF source_hash=installed THEN RETURN; END IF;
  IF source_hash<>'c0656f8484f99b19693f60efba64f6c83ac47491942c4489e83368d43746b722' THEN RAISE EXCEPTION 'unexpected refill definition'; END IF;
  SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE')
    INTO STRICT prior_acl,had_create FROM pg_namespace WHERE nspname='public';
  IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
  definition:=replace(definition,$old$  available bigint[];$old$,$new$  available bigint[];
  unproven text[];
  last_refill timestamptz;
  demand bigint;$new$);
  definition:=replace(definition,$old$  WITH hints AS MATERIALIZED ($old$,$new$  -- An expired hold permits a probe. Do not rely on that route for coverage
  -- until a live job started after the hold has succeeded on that model.
  SELECT ARRAY(SELECT h.model FROM public.collection_route_backoff h
               WHERE h.unavailable_until>statement_timestamp() OR NOT EXISTS (
                 SELECT FROM public.collection_jobs j
                  WHERE j.mode='live' AND j.network='finney' AND j.netuid=71
                    AND j.batch_id LIKE 'pool-%' AND j.model=h.model AND j.status='accepted'
                    AND j.created_at>=h.unavailable_until
                    AND j.created_at>=statement_timestamp()-interval '30 minutes'
               )) INTO unproven;
  WITH hints AS MATERIALIZED ($new$);
  definition:=replace(definition,$old$LIKE 'p8-%')]$old$,$new$LIKE 'p8-%'
                      AND NOT ((b.models->>s.slot::integer)=ANY(unproven)))]$new$);
  definition:=replace(definition,$old$  -- Count a single wave of qualification separately from regression work.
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
$old$,$new$  -- Keep the ordinary aggregate refill unchanged. For a covered pool allow
  -- one intact reserve after 15 minutes if less than 15 minutes of productive
  -- demand remains. Keep the 30-minute floor path for slower traffic.
  IF ready>=goal AND starts>0 THEN
    SELECT max(a.created_at) INTO last_refill
      FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
     WHERE a.applied AND s.purpose LIKE 'auto-refill:%';
    last_refill := coalesce(last_refill,'-infinity'::timestamptz);
    IF last_refill<statement_timestamp()-interval '15 minutes' THEN
      SELECT count(*) FILTER (WHERE j.created_at>=statement_timestamp()-interval '30 minutes'
                              AND j.status IN ('accepted','running') AND NOT (j.model=ANY(unproven))),
             count(*)>0
        INTO demand,qualification_only
        FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
       WHERE j.mode='live' AND j.network='finney' AND j.netuid=71 AND j.batch_id LIKE 'pool-%'
         AND j.created_at>=statement_timestamp()-interval '4 hours'
         AND j.created_at>last_refill AND lower(b.scenario_ids->>j.slot::integer) LIKE 'p8-%';
      qualification_only := qualification_only AND (
        (available[2]<lanes AND last_refill<statement_timestamp()-interval '30 minutes')
        OR (demand*2>=lanes AND available[2]*2<demand));
    END IF;
  END IF;
$new$);
  definition:=replace(definition,$old$AND NOT EXISTS (SELECT FROM public.collection_route_backoff h
                          WHERE h.model=item->>3 AND h.unavailable_until>statement_timestamp())$old$,$new$AND NOT ((item->>3)=ANY(unproven))$new$);
  EXECUTE definition;
  IF NOT EXISTS(SELECT FROM pg_proc p WHERE p.oid=fn AND to_jsonb(p)-'prosrc'=attrs
     AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')=installed)
  THEN RAISE EXCEPTION 'unexpected refill source or authority'; END IF;
  IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
  IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
  THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
