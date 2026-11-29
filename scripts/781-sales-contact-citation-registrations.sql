-- New paid contact desks identify the evidence that their existing graders require.
-- Preserve all prior immutable registrations. The operator qualifies new slots
-- through the existing collection_selected_slots allocation before scaling.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $registry$
DECLARE
 candidate record;
 current_hash text;
BEGIN
 FOR candidate IN SELECT * FROM (VALUES
    ('P9','sha256:bc01e547f16ce7869fda052cebcd44757f21179dd401a5ee28580c16921c0aa2','sha256:8fe551d2475495590f6e5407f7a666ee31b7364fef1c85873520334f30e1cbc1'),
    ('P10','sha256:fa96858329a26c2cddd8d9c0371180651132b8953091a77b0a9091e6357a01c7','sha256:e5002fbad2fd47558d70e6c06484f7ad95480e0215dd68cdca291d35569732eb')
 ) AS revisions(family,previous_hash,new_hash) LOOP
   current_hash := public.collection_registered_sandbox_v1(candidate.family)->>'registry_sha256';
   IF current_hash IS NULL OR current_hash NOT IN (candidate.previous_hash,candidate.new_hash) THEN
     RAISE EXCEPTION 'unexpected predecessor registration for %',candidate.family;
   END IF;
   INSERT INTO public.collection_registered_sandboxes (family,kind,registry_sha256,revision)
   VALUES (candidate.family,'train',candidate.new_hash,3)
   ON CONFLICT (family,revision) DO NOTHING;
   IF (public.collection_registered_sandbox_v1(candidate.family)->>'registry_sha256') IS DISTINCT FROM candidate.new_hash THEN
     RAISE EXCEPTION 'registered sandbox revision does not match %',candidate.family;
   END IF;
 END LOOP;
END $registry$;
COMMIT;
