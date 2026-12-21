-- Reasoning is a subset of completion tokens. Check each call before
-- grouping so another turn cannot mask a contradiction. The existing NULL
-- path withholds affected totals without changing the raw receipt or cost.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
DO $migration$
DECLARE
  fn regprocedure := 'public.collection_capture_summary_v1(date,date,text)'::regprocedure;
  body text;
  definition text;
  before_hash constant text := '5880073fb35b9b93aa592983bb98901c0d100d9b7e36da21418bc20df53db54c';
  after_hash constant text := '5c0dc3a73a6974303d71183a9a7d174364ad611de74eed1357e47cfedca73f88';
  attributes jsonb;
  expected_definition text;
BEGIN
  SELECT prosrc,pg_get_functiondef(oid),to_jsonb(p)-'prosrc'-'proargdefaults' INTO STRICT body,definition,attributes
    FROM pg_proc p WHERE oid=fn;
  IF encode(sha256(convert_to(body,'UTF8')),'hex') = after_hash THEN RETURN; END IF;
  IF encode(sha256(convert_to(body,'UTF8')),'hex') <> before_hash THEN
    RAISE EXCEPTION 'unexpected collection capture summary'; END IF;
  expected_definition := replace(definition,$old$           r.cost_microusd, u.reasoning_tokens$old$,
    $new$           r.cost_microusd,
           CASE WHEN u.reasoning_tokens > u.completion_tokens THEN NULL
                ELSE u.reasoning_tokens END AS reasoning_tokens$new$);
  EXECUTE expected_definition;
  -- Deparsed SQL binds defaults by value. Parser locations in pg_node_tree can change.
  IF pg_get_functiondef(fn) <> expected_definition OR NOT EXISTS (SELECT FROM pg_proc p WHERE oid=fn AND (to_jsonb(p)-'prosrc'-'proargdefaults')=attributes
          AND encode(sha256(convert_to(prosrc,'UTF8')),'hex')=after_hash) THEN
    RAISE EXCEPTION 'collection summary identity changed'; END IF;
END;
$migration$;
COMMIT;
