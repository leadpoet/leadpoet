-- Check the last four hours, at most, before raising the worker limit.
-- The setter holds the claim lock while it looks for a qualifying overlap. At 128
-- workers the previous 24-hour search ran over seven minutes, so a raise would have
-- stopped every claim. Four hours takes about 15 seconds. The window also selects the
-- jobs whose accounting is checked for the last hour, so it must exceed the two-hour
-- lease: a job that times out now was created over two hours ago. Every overlap,
-- funding and accounting rule stays in collection_worker_cohorts_v1, unchanged.
BEGIN;
SET LOCAL lock_timeout='10s';
SET LOCAL statement_timeout='30s';
DO $bound$
DECLARE
 fn regprocedure:='public.collection_set_worker_lanes_v1(integer)'::regprocedure;
 old_call text:='public.collection_worker_cohorts_v1(current_limit.lanes,current_limit.changed_at)';
 new_call text:='public.collection_worker_cohorts_v1(current_limit.lanes,greatest(current_limit.changed_at,statement_timestamp()-interval ''4 hours''))';
 def text;
BEGIN
 SELECT pg_get_functiondef(fn) INTO STRICT def FROM pg_proc f WHERE f.oid=fn
   AND f.proowner='lab_arena_owner'::regrole AND f.prosecdef;
 IF strpos(def,new_call)=0 THEN
  IF (length(def)-length(replace(def,old_call,'')))<>length(old_call)
  THEN RAISE EXCEPTION 'unexpected worker limit setter'; END IF;
  EXECUTE replace(def,old_call,new_call);
 END IF;
 IF EXISTS (SELECT FROM pg_proc f WHERE f.oid=fn
    AND (f.proowner<>'lab_arena_owner'::regrole OR NOT f.prosecdef OR EXISTS (
      SELECT FROM aclexplode(coalesce(f.proacl,acldefault('f',f.proowner))) a WHERE a.grantee<>f.proowner)))
 THEN RAISE EXCEPTION 'worker limit setter must remain owner-only'; END IF;
END $bound$;
COMMIT;
