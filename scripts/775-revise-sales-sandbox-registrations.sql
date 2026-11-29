-- Prospective admission for corrected P9/P10 worlds. Historical registry rows,
-- batch IDs, provider receipts and earned rewards remain immutable.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE registry_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

ALTER TABLE public.collection_registered_sandboxes
 ADD COLUMN revision integer NOT NULL DEFAULT 1 CHECK(revision>0),
 DROP CONSTRAINT collection_registered_sandboxes_pkey,
 ADD PRIMARY KEY(family,revision),
 ADD UNIQUE(family,registry_sha256);

DO $registry$
BEGIN
 IF public.collection_registered_sandbox_v1('P9')->>'registry_sha256' IS DISTINCT FROM
     'sha256:dbd16488760b192b79e2762b9fa1f967c8b37a8a6d58d5928e0d40fb425a53d0'
 OR public.collection_registered_sandbox_v1('P10')->>'registry_sha256' IS DISTINCT FROM
     'sha256:9d68e74d091899fc613453b7a941050421cc7994f34979e55442c8662c338936' THEN
  RAISE EXCEPTION 'unexpected predecessor sandbox registration';
 END IF;
END $registry$;
INSERT INTO public.collection_registered_sandboxes(family,kind,registry_sha256,revision) VALUES
 ('P9', 'train','sha256:bc01e547f16ce7869fda052cebcd44757f21179dd401a5ee28580c16921c0aa2',2),
 ('P10','train','sha256:fa96858329a26c2cddd8d9c0371180651132b8953091a77b0a9091e6357a01c7',2);

CREATE OR REPLACE FUNCTION public.collection_registered_sandbox_v1(p_family text) RETURNS jsonb
 LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $$
  SELECT jsonb_build_object('kind',kind,'registry_sha256',registry_sha256)
  FROM public.collection_registered_sandboxes WHERE family=p_family ORDER BY revision DESC LIMIT 1
$$;

DO $allocator$
DECLARE
 f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attrs jsonb;
 marker text := ' IF EXISTS(SELECT FROM public.collection_reference_successions WHERE parent_id=p_batch) THEN';
 guard text := $guard$
 -- A sender cannot relabel an old P9/P10 hash with the current registry.
 -- The suffix commits to both the active DB registration and actual settings
 -- fingerprint. Preserve existing lease readbacks, including their old packets.
 IF pooled AND NOT EXISTS (SELECT FROM public.collection_jobs WHERE job_id=p_job AND batch_id=p_batch) AND EXISTS (
    SELECT FROM jsonb_array_elements_text(p_scenarios) AS s(id)
    JOIN public.collection_registered_sandboxes reg ON reg.family=split_part(s.id,'-s',1) AND reg.revision>1
    WHERE s.id ~ '^P[1-9][0-9]{0,3}-s[123][0-9]{7}$'
 ) THEN
   IF (p_routes->>'_registry_settings_sha256') IS NULL
      OR (p_routes->>'_registry_settings_sha256') !~ '^sha256:[a-f0-9]{64}$'
      OR EXISTS (SELECT FROM jsonb_array_elements_text(p_scenarios) AS s(id)
                 WHERE split_part(s.id,'-s',1) <> split_part(p_scenarios->>0,'-s',1)
                    OR s.id !~ '^P[1-9][0-9]{0,3}-s[123][0-9]{7}$')
      OR p_batch IS DISTINCT FROM ('pool-' || encode(sha256(convert_to(
            (public.collection_registered_sandbox_v1(split_part(p_scenarios->>0,'-s',1))->>'registry_sha256')
            || '|' || (p_routes->>'_registry_settings_sha256'), 'UTF8')), 'hex')) THEN
    RETURN jsonb_build_object('error','current_sandbox_registration_required');
   END IF;
 END IF;
$guard$;
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE p.oid=f AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected governed allocator predecessor'; END IF;
 EXECUTE replace(body,marker,guard||marker);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN
  RAISE EXCEPTION 'allocator authority changed';
 END IF;
 IF NOT (SELECT had_create FROM pg_temp.registry_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.registry_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $allocator$;
NOTIFY pgrst,'reload schema';
COMMIT;
