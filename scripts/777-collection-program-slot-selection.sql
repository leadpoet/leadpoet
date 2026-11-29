-- Select existing frozen assignments for qualification or a prioritized teaching cohort.
-- The operator replaces the selection in one transaction. A spent slot stays selected
-- until the next plan, so exhausting a panel cannot silently start bulk work.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE slot_selection_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE public.collection_selected_slots (
 batch_id text NOT NULL CHECK (batch_id ~ '^pool-[0-9a-f]{64}$'),
 slot integer NOT NULL CHECK (slot>=0),
 PRIMARY KEY(batch_id,slot)
);
ALTER TABLE public.collection_selected_slots OWNER TO lab_arena_owner;
ALTER TABLE public.collection_selected_slots ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_selected_slots FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

DO $selection$
DECLARE
 f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attrs jsonb;
 marker text := 'AND NOT EXISTS(SELECT FROM public.collection_jobs claimed WHERE claimed.batch_id=p_batch AND claimed.slot=candidate.slot)';
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE p.oid=f AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected governed allocator slot selector'; END IF;
 EXECUTE replace(body,marker,marker||$where$
      AND (NOT EXISTS (SELECT FROM public.collection_selected_slots)
           OR EXISTS (SELECT FROM public.collection_selected_slots s WHERE s.batch_id=p_batch AND s.slot=candidate.slot))$where$);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN
   RAISE EXCEPTION 'allocator authority changed';
 END IF;
 IF NOT (SELECT had_create FROM pg_temp.slot_selection_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.slot_selection_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $selection$;
COMMIT;
