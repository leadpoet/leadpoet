-- Sales 1000 pilot review. Only synthetic controls 0 and 1 per judge.
-- No primary submissions, split reviews, selection, funding or dispatch.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY[
    'pool-9adf2d751b7628638b04242a06a09cc40a12ff1fe818bac5d1883611c4d8e729',
    'pool-5062137e34aa70e1e1b40ec9387c38991498e4edb91adde635472373c2734a59',
    'pool-ed1e8b07bd62f2de2f3079f740cdea76ab893624c53739fd46bc0076f60082c7',
    'pool-f7f7b893cf545a9c82d78f23aa4711377e78ee3e1b72885bdde5439c31a4b2b1',
    'pool-b3e7f9de0feeda57f7e6fdfd5a6e8144baef746e3e3f0105e845066d52c02d8e'];
  scopes text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C")
    INTO scopes FROM arena_ops.approved_scopes
   WHERE purpose LIKE 'A140 #227 judge review %';
  IF cardinality(scopes) IS DISTINCT FROM 34
     OR encode(sha256(convert_to(array_to_string(scopes,''),'UTF8')),'hex')
        IS DISTINCT FROM '5b3562a77a00296b0d0c3a419c98ed2897dba94c136119ef9c961903c725613c'
     OR (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=ANY(batches))<>5
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes) AND applied)
  THEN RAISE EXCEPTION 'A140 registration drift or prior activity'; END IF;

  UPDATE arena_ops.approved_scopes a SET enabled=true
    FROM (VALUES
    ('158bdaa9098e47855123441f773a964653c921a5ea28aa8bb970ed41275f22e6','A140 #227 judge review J01227 9adf2d751b76 window 1',92000),
    ('b92309ebbaa2dddb8b201e379c357ae731b5625b9b5181713b4f489ca63ec79d','A140 #227 judge review J02227 5062137e34aa window 1',8400),
    ('80bc75474d706e38c195c73b0e9571a7c7bbe5a12389855b62a5bb26f438b72a','A140 #227 judge review J03227 ed1e8b07bd62 window 1',52000)
    ) AS p(id,label,cap)
    WHERE a.scope_sha256=p.id AND a.purpose=p.label AND a.slot_count=2
      AND a.max_spend_microusd=p.cap AND NOT a.enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes) AND enabled)<>3
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND slot_count=2 AND
        (scope_sha256,purpose,max_spend_microusd) IN (VALUES
    ('158bdaa9098e47855123441f773a964653c921a5ea28aa8bb970ed41275f22e6','A140 #227 judge review J01227 9adf2d751b76 window 1',92000),
    ('b92309ebbaa2dddb8b201e379c357ae731b5625b9b5181713b4f489ca63ec79d','A140 #227 judge review J02227 5062137e34aa window 1',8400),
    ('80bc75474d706e38c195c73b0e9571a7c7bbe5a12389855b62a5bb26f438b72a','A140 #227 judge review J03227 ed1e8b07bd62 window 1',52000)
        ))<>3
  THEN RAISE EXCEPTION 'A140 must enable exactly the three synthetic control pairs'; END IF;
END $release$;
COMMIT;
