-- Extend only the existing evaluation lists. Keep selection and funding disabled.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control', 0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71', 0));
DO $rosters$
DECLARE
  ids constant text[] := ARRAY[
    'pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966',
    'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246',
    'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609'];
  anchor constant text := quote_literal('pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa')||','||quote_literal('pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd');
  fn regprocedure; expected integer; body text; patched text; attrs jsonb; fragment text;
  installed boolean;
BEGIN
  IF (SELECT count(*) FROM public.collection_evaluation_recovery_links
      WHERE batch_id=ANY(ids) AND slot IN (0,1) AND first_recovery_turn=0 AND parent_attempt=1)<>6
    OR (SELECT count(*) FROM arena_ops.approved_scopes
          WHERE purpose LIKE 'Sales 1000 recovery32 disabled group %' AND NOT enabled)<>11
    OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(ids))
    OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(ids))
  THEN RAISE EXCEPTION '1107 requires held, unused recovery scopes'; END IF;

  SELECT anchor||','||string_agg(quote_literal(v),',' ORDER BY i) INTO fragment
    FROM unnest(ids) WITH ORDINALITY AS t(v,i);
  FOR fn,expected IN SELECT * FROM (VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
  ) AS targets(proc,n) LOOP
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
      FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole;
    -- 1106 also names the three IDs in the atomic claim results, twice each.
    IF cardinality(string_to_array(body,anchor))<>expected+1
       OR (expected=1 AND fn::text LIKE '%collection_governed_claim_v1(%'
           AND strpos(body,'sales_recovery_link')=0)
    THEN RAISE EXCEPTION '1107 unexpected predecessor in %',fn; END IF;
    IF installed IS NULL THEN installed:=strpos(body,fragment)>0; END IF;
    IF installed IS DISTINCT FROM (strpos(body,fragment)>0)
    THEN RAISE EXCEPTION '1107 partial installation'; END IF;
    patched:=CASE WHEN installed THEN body ELSE replace(body,anchor,fragment) END;
    IF cardinality(string_to_array(patched,fragment))<>expected+1
       OR EXISTS (SELECT FROM unnest(ids) v WHERE cardinality(string_to_array(patched,quote_literal(v)))
          <> expected+1+CASE WHEN fn::text LIKE '%collection_governed_claim_v1(%' THEN 2 ELSE 0 END)
    THEN RAISE EXCEPTION '1107 unexpected evaluation membership in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION '1107 changed privileges in %',fn; END IF;
  END LOOP;
END
$rosters$;
COMMIT;
