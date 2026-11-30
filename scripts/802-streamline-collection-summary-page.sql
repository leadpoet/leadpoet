-- per_job already joins calls to its authenticated window_jobs rows by job ID.
-- Repeating that join inside calls made PostgreSQL underestimate the page and
-- rescan it for each job. Only rewrite the exact original aggregate.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
DO $migration$
DECLARE
  fn regprocedure := 'public.collection_capture_summary_v1(date,date,text)'::regprocedure;
  body text;
  definition text;
  before_hash constant text := 'ab1a4e161fd1fd5aa7c08bc959cc3db4dd70fc15e5da4b4aef96b4a1de9f2936';
  after_hash constant text := '5880073fb35b9b93aa592983bb98901c0d100d9b7e36da21418bc20df53db54c';
  attributes jsonb;
  expected_definition text;
BEGIN
  SELECT prosrc,pg_get_functiondef(oid),to_jsonb(p)-'prosrc'-'proargdefaults' INTO STRICT body,definition,attributes
    FROM pg_proc p WHERE oid=fn;
  IF encode(sha256(convert_to(body,'UTF8')),'hex') = after_hash THEN RETURN; END IF;
  IF encode(sha256(convert_to(body,'UTF8')),'hex') <> before_hash THEN
    RAISE EXCEPTION 'unexpected collection capture summary'; END IF;
  expected_definition := replace(definition,$old$    FROM window_jobs w
    JOIN public.collection_calls c ON c.job_id = w.job_id$old$,$new$    FROM public.collection_calls c$new$);
  EXECUTE expected_definition;
  -- Deparsed SQL binds defaults by value. Parser locations in pg_node_tree can change.
  IF pg_get_functiondef(fn) <> expected_definition OR NOT EXISTS (SELECT FROM pg_proc p WHERE oid=fn AND (to_jsonb(p)-'prosrc'-'proargdefaults')=attributes
          AND encode(sha256(convert_to(prosrc,'UTF8')),'hex')=after_hash) THEN
    RAISE EXCEPTION 'collection summary identity changed'; END IF;
END;
$migration$;
NOTIFY pgrst,'reload schema';
COMMIT;
