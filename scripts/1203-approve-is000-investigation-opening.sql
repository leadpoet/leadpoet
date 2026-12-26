-- Poet 882. Only IS000 slots 0 and 1, for separate supervised selection.
-- Native review 6e7b86296e66b60db810cf8ca066d6b118e1e65b582809d609d20a2c43713c25
-- No selection, job, claim, payment or additional grant.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $opening$
DECLARE
  study constant text := 'Muse IS (glimmer-investigation-value-2026-12-26) ';
  original constant text := 'a22f1b81bdc05f22ff058d84d10708c0b0225475';
  first_batch constant text := 'pool-65fbbceec1bfc54d38fd2666ec9b74cc7abb9d9e3be0aba83318ad602a5e09f9';
  opening constant text := 'f88091a50a3db30a5db3958792b5434b28dc605153b5ac3ac22c2416d9df87d3';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  scopes text[];
  batches text[];
  inventory text;
BEGIN
  SELECT array_agg(scope_sha256),
         string_agg(scope_sha256||'|'||purpose||'|'||slot_count||'|'||max_spend_microusd,
                    chr(10) ORDER BY scope_sha256 COLLATE "C")
    INTO scopes,inventory
    FROM (SELECT * FROM arena_ops.approved_scopes WHERE starts_with(purpose,study)
          ORDER BY scope_sha256 FOR UPDATE) locked;
  IF cardinality(scopes) IS DISTINCT FROM 256
     OR encode(sha256(convert_to(inventory,'UTF8')),'hex') IS DISTINCT FROM
        '52d5897c87c3d7a0258e1dbd4be51a3d006945bc8d56ae8de0e9c35a3b4e2431'
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
           AND purpose=study||'IS000 canary' AND slot_count=2 AND max_spend_microusd=45000)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
           AND enabled AND scope_sha256<>opening)
  THEN RAISE EXCEPTION 'IS scope inventory differs'; END IF;

  -- 1202 commits its roster before validating the replacement constraint.
  IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                  AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
  THEN RAISE EXCEPTION 'IS registration incomplete'; END IF;

  SELECT array_agg(batch_id ORDER BY (scenario_ids->>0) COLLATE "C") INTO batches
    FROM public.collection_batches WHERE (scenario_ids->>0) ~ '^IS[0-9]{3}-s1$';
  IF cardinality(batches) IS DISTINCT FROM 128 OR batches[1] IS DISTINCT FROM first_batch
     OR encode(sha256(convert_to(array_to_string(batches,''),'UTF8')),'hex') IS DISTINCT FROM
        'c9da1dd1527831840461a2b7544575f37c719ff838b89fbbf112cc9f38e89c02'
     OR (SELECT count(*) FROM unnest(batches) WITH ORDINALITY AS x(bid,n)
         JOIN public.collection_batches b ON b.batch_id=x.bid
         JOIN public.collection_evaluation_rosters r ON r.batch_id=x.bid
         WHERE r.namespace='evaluation' AND r.purpose='evaluation_chat_v1'
           AND r.canary_slots=ARRAY[0,1] AND r.slot_caps=caps AND r.max_unique_requests=64
           AND r.route_map=jsonb_build_object(model_id,'deepinfra/fp4')
           AND b.harness_commit=original AND b.mode='live' AND b.budgets=caps
           AND b.prices=jsonb_build_object(model_id,0)
           AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
           AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
           AND b.scenario_ids=(SELECT jsonb_agg('IS'||lpad((x.n-1)::text,3,'0')||'-s'||i ORDER BY i)
                              FROM generate_series(1,20) i))<>128
  THEN RAISE EXCEPTION 'IS batch or route differs'; END IF;
  IF EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
  THEN RAISE EXCEPTION 'IS already has activity'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=opening AND NOT enabled;
  IF (SELECT array_agg(scope_sha256) FROM arena_ops.approved_scopes
      WHERE starts_with(purpose,study) AND enabled) IS DISTINCT FROM ARRAY[opening]
  THEN RAISE EXCEPTION 'IS unexpected enabled scope'; END IF;
END $opening$;
COMMIT;
