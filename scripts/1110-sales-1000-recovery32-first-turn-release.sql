-- Card 468. Admit the remaining 21 first-turn failures to the native queue.
-- Scope activation only. No selection, retry, history reuse or billing change.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control', 0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71', 0));
DO $rosters$
DECLARE
  ids constant text[] := ARRAY[
    'pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29',
    'pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635',
    'pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8'];
  anchor constant text := quote_literal('pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa')||','||quote_literal('pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd');
  fn regprocedure; expected integer; body text; patched text; attrs jsonb; fragment text;
  installed boolean;
BEGIN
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
    -- 1109 also names the three IDs in the atomic claim results, twice each.
    IF cardinality(string_to_array(body,anchor))<>expected+1
       OR (expected=1 AND fn::text LIKE '%collection_governed_claim_v1(%'
           AND strpos(body,'sales_recovery_link')=0)
    THEN RAISE EXCEPTION '1110 unexpected predecessor in %',fn; END IF;
    IF installed IS NULL THEN installed:=strpos(body,fragment)>0; END IF;
    IF installed IS DISTINCT FROM (strpos(body,fragment)>0)
    THEN RAISE EXCEPTION '1110 partial installation'; END IF;
    patched:=CASE WHEN installed THEN body ELSE replace(body,anchor,fragment) END;
    IF cardinality(string_to_array(patched,fragment))<>expected+1
       OR EXISTS (SELECT FROM unnest(ids) v WHERE cardinality(string_to_array(patched,quote_literal(v)))
          <> expected+1+CASE WHEN fn::text LIKE '%collection_governed_claim_v1(%' THEN 2 ELSE 0 END)
    THEN RAISE EXCEPTION '1110 unexpected evaluation membership in %',fn; END IF;
    IF patched<>body THEN EXECUTE patched; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
    THEN RAISE EXCEPTION '1110 changed privileges in %',fn; END IF;
  END LOOP;
END
$rosters$;
DO $release$
DECLARE
  targets text[]; changed integer;
BEGIN
  WITH tail(scope_sha256,batch_id,n,slots,cap) AS (VALUES
    ('0ee61cd12a100dd09a83ffef70266fbcd06d0f08195379501e0e1ecbaf80152f', 'pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246', 9, 1, 121161),
    ('1af8c543198ab3ba06a2d8bb149abb264f93ffd14aca65014e6d6973abcd2ebc', 'pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635', 5, 10, 15830),
    ('421b0293f0dbe1b042b87b161b9cf5c9a3e87486c2e012cdf26e176782153472', 'pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8', 6, 4, 5956),
    ('752b4f0086bde4b1e777be43c5d5bbff260998e8fb1be2ab8258763ea04c5fe4', 'pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609', 4, 4, 14420),
    ('89f67adf10a99043cefd5d33c5d5e5d12335b0ef97033780076526710db6f72f', 'pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29', 1, 2, 104450))
  SELECT array_agg(t.scope_sha256) INTO targets FROM tail t
    JOIN arena_ops.approved_scopes a USING(scope_sha256)
   WHERE a.slot_count=t.slots AND a.max_spend_microusd=t.cap
     AND a.purpose=format('Sales 1000 recovery32 disabled group %s tail',t.n)
     AND (SELECT count(*) FROM public.collection_evaluation_recovery_links l
           WHERE l.batch_id=t.batch_id AND l.first_recovery_turn=0 AND l.parent_attempt=1
           AND NOT EXISTS (SELECT FROM public.collection_selected_slots s
                             WHERE (s.batch_id,s.slot)=(l.batch_id,l.slot)))=t.slots;
  IF cardinality(targets) IS DISTINCT FROM 5
    OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets))<>21
    OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets))<>261817
    OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(targets))
    OR (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE purpose LIKE 'Sales 1000 recovery32 disabled group % opening' AND enabled)<>3
    OR (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE purpose LIKE 'Sales 1000 recovery32 disabled group % tail' AND NOT scope_sha256=ANY(targets) AND NOT enabled)<>3
    OR (SELECT count(*) FROM public.collection_evaluation_recovery_links)<>32
    OR (SELECT count(*) FROM public.collection_selected_slots s JOIN public.collection_evaluation_recovery_links l
          USING(batch_id,slot))<>6
    OR (SELECT count(*) FROM public.collection_jobs j JOIN public.collection_evaluation_recovery_links l
          USING(batch_id,slot))<>6
    OR (SELECT count(*) FROM public.collection_jobs j JOIN public.collection_evaluation_recovery_links l
          USING(batch_id,slot) JOIN public.collection_selected_slots s USING(batch_id,slot)
         WHERE l.first_recovery_turn=0 AND j.status='accepted' AND j.attempt=1 AND j.slot IN (0,1)
           AND public.collection_evaluation_canary_complete_v1(j.batch_id)
           AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL)<>6
    OR (SELECT count(*) FROM public.collection_jobs j JOIN public.collection_evaluation_recovery_links l USING(batch_id,slot)
          JOIN public.collection_calls c ON c.job_id=j.job_id
          JOIN public.collection_call_receipts r ON r.job_id=j.job_id AND r.request_id=c.request_id
          JOIN public.collection_vault_dispatches d ON d.job_id=j.job_id AND d.request_id=c.request_id
         WHERE r.http_status=200 AND r.cost_microusd BETWEEN 1 AND c.reserved_microusd
           AND d.receipt#>>'{document,standing_job}'=j.job_id::text
           AND d.receipt#>>'{document,standing_request}'=c.request_id
           AND d.receipt#>>'{document,request_sha256}'=c.request_hash
           AND d.receipt#>>'{document,response_sha256}'=r.response_hash)<>16
  THEN RAISE EXCEPTION '1110 recovery openings, held history, receipts or approved limits differ'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed NOT IN (0,5) THEN RAISE EXCEPTION '1110 partial scope release'; END IF;
END
$release$;
COMMIT;
