-- Approve the rest of the P-panel open-teacher ceiling read price check, slots 2 to 79 of each of
-- the three two-arm rosters migration 929 registered (the other 39 of its 40 units for all six open
-- teachers), with every one of those 234 slots capped at 150,000 micro-USD (0.15 USD) of provider
-- charges: 35,100,000 micro-USD of caps, at most 45.63 USD of SN71 subnet emissions at the 1.30x
-- reward rate. With the canaries' full 8,000,000 micro-USD of caps (10.40 USD) the whole read is
-- bounded at 56.03 USD, inside the 60 USD Gavin approved on Dec 11, evaluation only.
-- The canaries on PH8-s40000053 settled accepted on Dec 11 at 5,000 (Qwen3.8-27B), 7,308
-- (DeepSeek-V4-Pro), 27,581 (Kimi-K3.1-Pro), 7,248 (Mistral-Large-4) and 2,596
-- (Nemotron-3.5-Super-VL) micro-USD of provider cost; DeepSeek-V4.1-Flash was still running after 20
-- requests and 3,756 micro-USD. 150,000 is about 5x the largest canary, so the cap should bind
-- rarely; a run that reaches it ends unfunded like any capped run. Flash's slots are safe to approve
-- before its canary settles: the evaluation job guard keeps all 78 remainder slots of the
-- Nemotron+Flash roster closed until collection_evaluation_canary_complete_v1 passes for it.
--
-- The batches keep their manifests, IDs and per-model caps, so the canary pair (slots 0 and 1) keeps
-- its ranked caps and the receipts 929 approved. The per-slot cap is one function,
-- arena_ops.slot_cap_override_v1(batch, slot): 150,000 for slots 2 to 79 of these three
-- batches, NULL elsewhere. Every place that tied a slot's cap to its model's cap reads it first:
--   * collection_synthetic_key_scope: a job row of slots 2 to 79 must carry budget_microusd=150000
--     (written as literals, like the rest of that check);
--   * the queue classifier: a receipt or selection names 150,000 for those slots, or it mismatches;
--   * the governed claim: it selects, funds and writes the job at the slot's cap;
--   * the rank floors (collection_phase_grant_map_v1), whose source digest the claim and the
--     lower-rank hint pin, so a selected capped slot does not leave lower ranks without room;
--   * the job price and evaluation job guards, and the gateway's evaluation request check.
-- The reservation path then holds a job's reserved and billed provider charges to its
-- budget_microusd, and its verified bill must lie within it, so no slot 2 to 79 can bill above
-- 0.15 USD. Each receipt is what `python -m scripts.collection_p_panel plan --stage
-- <pair>_price_check --scope remainder --receipt <file>` writes. The 760-unit `<pair>_remainder`
-- stages stay unregistered. Routes, the evaluation-only training status, the 1.30x reward rate,
-- grading and payment are unchanged. Requires migration 929.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE OR REPLACE FUNCTION arena_ops.slot_cap_override_v1(p_batch text,p_slot bigint)
RETURNS bigint LANGUAGE sql IMMUTABLE PARALLEL SAFE SET search_path=pg_catalog AS $cap$
 SELECT CASE WHEN p_batch IN (
   'pool-229354a5556900de9046e521a90c3abf390e71faca4569189de6fdcb36a64e99',
   'pool-907e0816645f1e0ce19ddcfad15ef4034c786d4041cf2f941d1147fa550b3578',
   'pool-5f542f2c86f65184b0488c2f3c0981e71babfffa8c11f86530e7345f51b2eca6')
   AND p_slot BETWEEN 2 AND 79 THEN 150000::bigint END
$cap$;
ALTER FUNCTION arena_ops.slot_cap_override_v1(text,bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.slot_cap_override_v1(text,bigint) FROM PUBLIC;
DO $acl$
DECLARE r name;
BEGIN
 FOR r IN SELECT rolname FROM pg_roles WHERE rolname IN ('anon','authenticated','service_role','lab_arena_service') LOOP
  EXECUTE format('REVOKE ALL ON FUNCTION arena_ops.slot_cap_override_v1(text,bigint) FROM %I',r);
 END LOOP;
END $acl$;

DO $cap$
DECLARE
 qwen_deepseek constant text:='pool-229354a5556900de9046e521a90c3abf390e71faca4569189de6fdcb36a64e99';
 kimi_mistral constant text:='pool-907e0816645f1e0ce19ddcfad15ef4034c786d4041cf2f941d1147fa550b3578';
 nemotron_flash constant text:='pool-5f542f2c86f65184b0488c2f3c0981e71babfffa8c11f86530e7345f51b2eca6';
 cap_fn constant text:='arena_ops.slot_cap_override_v1';
 claim_fn constant regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 consume_fn constant regprocedure:='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure;
 grant_fn constant regprocedure:='public.collection_phase_grant_map_v1(text)'::regprocedure;
 hint_fn constant regprocedure:='public.collection_hint_lower_ranks_closed_v1()'::regprocedure;
 f regprocedure; body text; attrs jsonb; edit record; pair record; at integer; seg text; old_case text; changed boolean;
 old_pin text; new_pin text;
BEGIN
 IF to_regclass('arena_ops.approved_scopes') IS NULL
    OR to_regprocedure('arena_ops.classify_registered_draws(jsonb)') IS NULL THEN
  RAISE EXCEPTION 'migration 931 requires the queue priority operator';
 END IF;
 IF (SELECT count(*) FROM public.collection_evaluation_rosters
     WHERE batch_id IN (qwen_deepseek,kimi_mistral,nemotron_flash)) <> 3 THEN
  RAISE EXCEPTION 'migration 931 requires migration 929';
 END IF;
 -- The full-cap remainder receipts were never approved, and must stay so.
 IF EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256 IN (
     '0dbf60d4bfe053be3aa10c6f89db6cd9762bcf9053d612f2e9d36f8c8d57d044',
     '999036ee4022f0cad6f950406e8efdbb18d7ddbc2b5f800665485e43ce071949',
     '8f6787466560fbb79ac9f28be03c5d5f0d11e41d48666b63ffcf02d0c3a505c9')) THEN
  RAISE EXCEPTION 'a full-cap open-teacher remainder receipt is approved';
 END IF;
 -- No slot 2 to 79 of these batches may already be issued or selected above the slot cap.
 IF EXISTS (SELECT FROM public.collection_jobs WHERE batch_id IN (qwen_deepseek,kimi_mistral,nemotron_flash)
              AND slot>=2 AND budget_microusd<>150000)
    OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id IN (qwen_deepseek,kimi_mistral,nemotron_flash)
              AND slot>=2 AND draw_cap IS DISTINCT FROM 150000) THEN
  RAISE EXCEPTION 'an open-teacher remainder slot is issued or selected above the 150000 cap';
 END IF;

 -- A rank's floor reads the slot's cap too: otherwise a selected capped slot would count as an
 -- unregistered draw and leave every lower rank no room. The claim and the lower-rank hint pin this
 -- function's source digest, so both move to the new digest with it.
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc',encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')
 INTO STRICT body,attrs,old_pin FROM pg_proc p WHERE p.oid=grant_fn AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,cap_fn)=0 THEN
  IF cardinality(string_to_array(body,'(b.budgets->>(b.models->>h.slot))::bigint IS DISTINCT FROM h.draw_cap'))<>2 THEN
   RAISE EXCEPTION 'unexpected rank floor predecessor';
  END IF;
  EXECUTE replace(body,'(b.budgets->>(b.models->>h.slot))::bigint IS DISTINCT FROM h.draw_cap',
                  'coalesce('||cap_fn||'(h.batch_id,h.slot),(b.budgets->>(b.models->>h.slot))::bigint) IS DISTINCT FROM h.draw_cap');
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=grant_fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'function privileges changed in %',grant_fn; END IF;
 END IF;
 SELECT encode(sha256(convert_to(p.prosrc,'UTF8')),'hex') INTO STRICT new_pin FROM pg_proc p WHERE p.oid=grant_fn;
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=hint_fn AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,new_pin)=0 THEN
  IF old_pin=new_pin OR cardinality(string_to_array(body,old_pin))<>2 THEN
   RAISE EXCEPTION 'unexpected rank floor pin in %',hint_fn;
  END IF;
  EXECUTE replace(body,old_pin,new_pin);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=hint_fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'function privileges changed in %',hint_fn; END IF;
 END IF;

 -- Each function reads the slot's cap before its model's. A function already reading it is skipped.
 FOR f IN SELECT e.fn FROM (VALUES
  ('arena_ops.classify_registered_draws(jsonb)'::regprocedure),(claim_fn),
  ('public.collection_approved_job_price_v1()'::regprocedure),
  ('public.collection_evaluation_job_guard_v1()'::regprocedure),(consume_fn)
 ) e(fn) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  CONTINUE WHEN strpos(body,cap_fn)>0;
  FOR edit IN SELECT * FROM (VALUES
   ('arena_ops.classify_registered_draws(jsonb)'::regprocedure,
    'OR b.budgets->>x.model IS DISTINCT FROM x.cap::text',
    'OR coalesce('||cap_fn||'(x.batch,x.slot)::text,b.budgets->>x.model) IS DISTINCT FROM x.cap::text',1),
   (claim_fn,
    '(p_budgets->>(p_models->>candidate.slot))::bigint',
    'coalesce('||cap_fn||'(p_batch,candidate.slot),(p_budgets->>(p_models->>candidate.slot))::bigint)',6),
   (claim_fn,old_pin,new_pin,1),
   (claim_fn,
    'spending:=(p_budgets->>generator)::bigint;',
    'spending:=coalesce('||cap_fn||'(p_batch,n),(p_budgets->>generator)::bigint);',1),
   -- The released-slot check, plus 872's correction-pair check where 872 is installed (production
   -- never applied it, so its claim has only the first).
   (claim_fn,
    'draw_cap=(p_budgets->>generator)::bigint',
    'draw_cap=coalesce('||cap_fn||'(p_batch,n),(p_budgets->>generator)::bigint)',
    CASE WHEN strpos(body,'IF training_pair.teacher IS NOT NULL AND NOT EXISTS (')>0 THEN 2 ELSE 1 END),
   ('public.collection_approved_job_price_v1()'::regprocedure,
    '(b.budgets->>NEW.model)::bigint=NEW.budget_microusd',
    'coalesce('||cap_fn||'(NEW.batch_id,NEW.slot),(b.budgets->>NEW.model)::bigint)=NEW.budget_microusd',2),
   ('public.collection_evaluation_job_guard_v1()'::regprocedure,
    '(b.budgets->>NEW.model)::bigint IS DISTINCT FROM NEW.budget_microusd',
    'coalesce('||cap_fn||'(NEW.batch_id,NEW.slot),(b.budgets->>NEW.model)::bigint) IS DISTINCT FROM NEW.budget_microusd',1),
   ('public.collection_evaluation_job_guard_v1()'::regprocedure,
    '(e.slot_caps->>NEW.model)::bigint IS DISTINCT FROM NEW.budget_microusd',
    'coalesce('||cap_fn||'(NEW.batch_id,NEW.slot),(e.slot_caps->>NEW.model)::bigint) IS DISTINCT FROM NEW.budget_microusd',1),
   (consume_fn,
    'e.slot_caps->>p_model IS DISTINCT FROM j.budget_microusd::text',
    'coalesce('||cap_fn||'(j.batch_id,j.slot)::text,e.slot_caps->>p_model) IS DISTINCT FROM j.budget_microusd::text',1)
  ) v(fn,old,new,n) WHERE v.fn=f LOOP
   IF cardinality(string_to_array(body,edit.old))<>edit.n+1 THEN
    RAISE EXCEPTION 'unexpected slot cap predecessor in %: %',f,edit.old;
   END IF;
   body:=replace(body,edit.old,edit.new);
  END LOOP;
  EXECUTE body;
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'function privileges changed in %',f; END IF;
 END LOOP;

 -- A job row of slots 2 to 79 of these batches must carry the slot's cap, whatever path writes it.
 -- The scope stays literal: a row check calls no function, so no writer needs a new privilege.
 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 changed:=false;
 FOR pair IN SELECT * FROM (VALUES (qwen_deepseek,1000000,2000000),(kimi_mistral,2500000,1500000),
                                   (nemotron_flash,500000,500000)) v(batch,even_cap,odd_cap) LOOP
  old_case:=format(E'(budget_microusd =\nCASE\n    WHEN ((slot %% (2)::bigint) = 0) THEN %s\n    ELSE %s\nEND)',
                   pair.even_cap,pair.odd_cap);
  IF cardinality(string_to_array(body,quote_literal(pair.batch)||'::text'))<>2 THEN
   RAISE EXCEPTION 'unexpected synthetic key scope for %',pair.batch;
  END IF;
  at:=strpos(body,quote_literal(pair.batch)||'::text');
  seg:=substr(body,at);
  seg:=left(seg,strpos(seg,'(deepline_key_id IS NULL)'));
  IF strpos(seg,old_case)>0 THEN
   at:=at+strpos(seg,old_case)-1;
   body:=left(body,at-1)
     ||format('(budget_microusd = CASE WHEN slot >= 2 THEN 150000 WHEN slot %% 2 = 0 THEN %s ELSE %s END)',
              pair.even_cap,pair.odd_cap)
     ||substr(body,at+length(old_case));
   changed:=true;
  ELSIF strpos(seg,E'WHEN (slot >= 2) THEN 150000\n')=0 THEN
   RAISE EXCEPTION 'unexpected synthetic key scope cap for %',pair.batch;
  END IF;
 END LOOP;
 IF changed THEN
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format('ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK (%s) NOT VALID',body);
 END IF;
END $cap$;

DO $approve$
BEGIN
 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
       ('48446c2b774591463a611f8f6c0fc855cf39e0747d1458057cd17a37973f8095',2,3000000::bigint),
       ('3228f4c8552bf59e8bd4205ba7d2cc4df9e41ed0d413ffba39b0738ba7a56360',2,4000000::bigint),
       ('6d99c14bb0a0a88687d2e4cc6c3a0dacb7f44a99b892dff8f1f8a6bd5a6db6a3',2,1000000::bigint)))
    <> 3 THEN
  RAISE EXCEPTION 'migration 929 open-teacher canary scopes are missing';
 END IF;

 INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
  ('a68bb74abf729d7d88bb37ecf00986a87833626d086c85cd50f531ecee673565',
   'SN71 P-panel open-teacher ceiling price check Qwen3.8-27B+DeepSeek-V4-Pro remainder (78 slots, 39 units, 0.15 USD each)',78,11700000),
  ('912a9d69cb9022feeea968c7b38f255de3dd7c391cd2a76b607542c85716f0fc',
   'SN71 P-panel open-teacher ceiling price check Kimi-K3.1-Pro+Mistral-Large-4 remainder (78 slots, 39 units, 0.15 USD each)',78,11700000),
  ('b01b0511d22a0e1d4d490d0ec80454789cdd19b99a4eddd8b998f876689a1f7a',
   'SN71 P-panel open-teacher ceiling price check Nemotron-3.5-Super-VL+DeepSeek-V4.1-Flash remainder (78 slots, 39 units, 0.15 USD each)',78,11700000)
 ON CONFLICT (scope_sha256) DO NOTHING;

 IF (SELECT count(*) FROM arena_ops.approved_scopes
     WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
       ('a68bb74abf729d7d88bb37ecf00986a87833626d086c85cd50f531ecee673565',78,11700000::bigint),
       ('912a9d69cb9022feeea968c7b38f255de3dd7c391cd2a76b607542c85716f0fc',78,11700000::bigint),
       ('b01b0511d22a0e1d4d490d0ec80454789cdd19b99a4eddd8b998f876689a1f7a',78,11700000::bigint)))
    <> 3 THEN
  RAISE EXCEPTION 'approved 931 evaluation scopes differ';
 END IF;
END $approve$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
