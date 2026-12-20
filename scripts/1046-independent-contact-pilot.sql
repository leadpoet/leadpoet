-- Poet contact-independent-v1, audit only. The verified migration helper loads
-- the eight original receipts into a session-local table via COPY. No private
-- identifiers in source, no worker, signing, claim, release or payment changes.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $registration$
DECLARE
  registry constant text := '07150384bb3b5a0ccf1139743d2caac24f482bef36f2c07f4ab1dd08f2049ef5';
  witnessed constant text := 'b45ed09a2b57afbf135de327c61ad1cd8f99d9ea73ba1d20f3a8924c132c92a5';
  harness constant text := 'a313358165fbb69ee641b9c799f432f1b0fc6665';
  terms constant text := 'sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
  pins text[];
  docs jsonb[];
  arm record;
  rows_ jsonb;
  bid text;
  ids text[] := '{}';
  scenarios jsonb;
  first_scenarios jsonb;
  model_list jsonb;
  caps jsonb;
  routes jsonb;
  purpose_ text;
  n integer;
BEGIN
  SELECT array_agg(encode(sha256(decode(wire_hex,'hex')),'hex') ORDER BY ordinal)
    INTO pins FROM pg_temp.ci1_receipts;
  IF cardinality(pins) IS DISTINCT FROM 8
     OR (SELECT count(DISTINCT d) FROM unnest(pins) d) <> 8
     OR encode(sha256(convert_to(registry || array_to_string(pins,''),'UTF8')),'hex') <> witnessed
  THEN RAISE EXCEPTION 'contact pilot receipt binding differs'; END IF;

  -- Keep the stored IDs restricted to the owner. Check application roles
  -- for effective read access and the ability to assume ownership as well.
  IF NOT EXISTS (SELECT FROM pg_class WHERE oid='public.collection_batches'::regclass
                 AND relowner='lab_arena_owner'::regrole AND relrowsecurity)
     OR EXISTS (SELECT FROM pg_roles r
                WHERE r.rolname IN ('anon','authenticated','service_role','lab_arena_service',
                                    'arena_queue_priority','arena_queue_executor')
                  AND (pg_has_role(r.oid,'lab_arena_owner'::regrole,'MEMBER')
                       OR has_column_privilege(r.oid,'public.collection_batches','scenario_ids','SELECT')))
     OR EXISTS (SELECT FROM pg_class c, aclexplode(c.relacl) a
                WHERE c.oid='public.collection_batches'::regclass AND a.grantee<>c.relowner
                  AND a.privilege_type='SELECT')
     OR EXISTS (SELECT FROM pg_attribute c, aclexplode(c.attacl) a
                WHERE c.attrelid='public.collection_batches'::regclass AND c.attname='scenario_ids'
                  AND a.grantee<>'lab_arena_owner'::regrole AND a.privilege_type='SELECT')
  THEN RAISE EXCEPTION 'contact pilot batch visibility changed'; END IF;

  SELECT array_agg(convert_from(decode(wire_hex,'hex'),'UTF8')::jsonb ORDER BY ordinal)
    INTO docs FROM pg_temp.ci1_receipts;
  FOR arm IN SELECT * FROM (VALUES
    (1,'ci1_sonnet','anthropic/claude-sonnet-5.5','google-vertex/global',150000),
    (3,'ci1_kimi','moonshotai/kimi-k3.1-pro','deepinfra/bf16',150000),
    (5,'ci1_pro','deepseek/deepseek-v4-pro-0813','nebius/fp8',150000),
    (7,'ci1_opus','anthropic/claude-opus-5.5','google-vertex/global',500000)
  ) AS a(start_at,stage,model,route,cap) ORDER BY start_at LOOP
    rows_ := (docs[arm.start_at]->'slots') || (docs[arm.start_at+1]->'slots');
    bid := rows_->0->>0;
    ids := array_append(ids,bid);
    SELECT jsonb_agg(draw->2 ORDER BY i), jsonb_agg(draw->3 ORDER BY i)
      INTO scenarios,model_list FROM jsonb_array_elements(rows_) WITH ORDINALITY AS unit(draw,i)
     WHERE draw = jsonb_build_array(bid,i-1,draw->2,arm.model,1,arm.cap);
    IF jsonb_array_length(scenarios) IS DISTINCT FROM 20
       OR (SELECT count(DISTINCT id) FROM jsonb_array_elements_text(scenarios) id) <> 20
       OR (first_scenarios IS NOT NULL AND first_scenarios IS DISTINCT FROM scenarios)
    THEN RAISE EXCEPTION 'contact pilot draw differs'; END IF;
    first_scenarios := scenarios;
    routes := jsonb_build_object(arm.model,arm.route);
    caps := jsonb_build_object(arm.model,arm.cap);

    INSERT INTO public.collection_evaluation_rosters
      (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
    VALUES (bid,'evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_evaluation_rosters e WHERE e.batch_id=bid
        AND (e.namespace,e.purpose,e.route_map,e.slot_caps,e.canary_slots,e.max_unique_requests)
          = ('evaluation','evaluation_chat_v1',routes,caps,ARRAY[0,1],64)
    ) THEN RAISE EXCEPTION 'contact pilot roster conflict'; END IF;

    INSERT INTO public.collection_batches
      (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
    VALUES (bid,'live',harness,scenarios,model_list,jsonb_build_object(arm.model,0),caps,terms)
    ON CONFLICT (batch_id) DO NOTHING;
    IF NOT EXISTS (
      SELECT FROM public.collection_batches b WHERE b.batch_id=bid
        AND (b.mode,b.harness_commit,b.scenario_ids,b.models,b.prices,b.budgets,b.experiment_terms_hash)
          = ('live',harness,scenarios,model_list,jsonb_build_object(arm.model,0),caps,terms)
    ) THEN RAISE EXCEPTION 'contact pilot batch conflict'; END IF;

    FOR k IN arm.start_at..(arm.start_at+1) LOOP
      n := CASE WHEN k=arm.start_at THEN 2 ELSE 18 END;
      purpose_ := 'contact-independent-v1-' || arm.stage || CASE WHEN n=2 THEN '-canary' ELSE '-remainder' END;
      IF docs[k]->>'scope' IS DISTINCT FROM purpose_
         OR jsonb_array_length(docs[k]->'slots') IS DISTINCT FROM n
      THEN RAISE EXCEPTION 'contact pilot window differs'; END IF;
      INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
      VALUES(pins[k],purpose_,n,n*arm.cap,false)
      ON CONFLICT (scope_sha256) DO NOTHING;
      IF NOT EXISTS (
        SELECT FROM arena_ops.approved_scopes a WHERE a.scope_sha256=pins[k] AND NOT a.enabled
          AND (a.purpose,a.slot_count,a.max_spend_microusd)=(purpose_,n,n*arm.cap)
        FOR UPDATE
      ) THEN RAISE EXCEPTION 'contact pilot scope conflict'; END IF;
    END LOOP;
  END LOOP;

  IF (SELECT count(DISTINCT v) FROM unnest(ids) v) <> 4
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(pins)) <> 19000000
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(ids))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(ids))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                WHERE source_batch=ANY(ids) OR successor_batch=ANY(ids))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(pins))
     OR EXISTS (SELECT FROM arena_ops.approved_scopes
                 WHERE purpose LIKE 'contact-independent-v1-%' AND scope_sha256<>ALL(pins))
  THEN RAISE EXCEPTION 'reconcile contact pilot inventory and prior activity'; END IF;
END $registration$;
DROP TABLE pg_temp.ci1_receipts;
COMMIT;
