-- Poet 907. After all 150 signed prior returns, enable the 450 untouched main remainders.
-- Require the reviewed Poet 907 pilot decision and full preflight before application.
-- Private evidence verification SHA256 3a1d061fe21f876bf35dc91a2a21f9411cf47f1a843b04b93723397938ea0f59
-- No selection, funding change, claim, new draw or cross-study approval.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $opening$
DECLARE
  study constant text := 'Muse CL (glimmer-contract-read-2026-12-26) ';
  previous constant text[] := ARRAY[
    '16ff8750e560a5fe609ffe55aaf5401ad26dbff35e376cd5ebb64533a25912d4',
    '4ba8a162ff933d694d1d63e93fde1fb086409111089f33219b336b6a4dcdbb5d',
    'f30a073bf4c001c14f728da64121989b7983fe7edfc695984fe086a561a6a83d',
    '45c38586e6d2650cbefb7bd1bba331c7cf98ae0e64eb5f0f070b8f0393b33aab',
    '0c0cbedab15fcd85df605f134fdaaa690dbb535f374ded54c2f8002d2d8c6a44',
    'f259820270126faef5ddb726dfe093897af9d0fcf023cbe0923e09518be20f91',
    '796a386003edabd732d2dce1b1394c1008fe0e24e58be9cf18d922a76eeeea57',
    '3954f0ac0f998cc55905552fb50fcf3caf4b3e8184daba9cad68850a7d5a2e75',
    'a7bf71aa0b507fd55ff3597e11e6c1587bfae92ed94640d9bd06536d903d414e',
    '3ba1beb86cafcd6cf88d24dfe147377ad45927efe87b9b6712a41466514c4918',
    '144c68a5cb51fe5a8b0242bc8b29f80b26abdf12b292c82e8c2ece48ede56713',
    'b54f78c4616a9444af12e2ec5455f2c367957001c9e60a6bf5e1a5300488348f',
    '9f8e3322ddb60432a92f2c59d6fb9e4752cbf3ac9e24f23a51f71f564a6e290e',
    'd208fde4ed6a2edeb2ed9b371a9b9d15d386567844c40d72b257a60851bb3e1a',
    'c79cc4b3fcfcc47bdbd45398f5d2f97f5667ea8f26cb51fd7a84ac9141b843d1',
    '6302ea4e36c9ff3e21b0ef62dd914ac48f0540238aa4e36b9f199d776582c73d',
    '9e9a32878eaf678aebed762dd1dc68f9ee61d8bc5d06fe539c54c75fc2dc83fc',
    'b0cb9a5bc109d38bcaa4cc07774d5c16ac0379591cac64f48890f930476234a3',
    '1f2add3c5017af0db4691ef237f2e498023785da74eb16794a8bad7bf528b798',
    'a24d84d27650bdaafc5a24f3a781e5102a38fdd90d00ecd2974df4388f755685',
    '7bf12c05331c28729cd1007723ca8eeab81f22f08bb9c511454516c44a8dc6f8',
    'e91e33266f6dd3c306823f33c9ce90fb14ce41e8741f5a5d1dc2ada8241bef4f',
    'e6df27901ea0b2b69e8cf46500beb61a4dff89dad3af860e8c992ebb9937f3fb',
    '086e86f168e9f884130b9653f201ee8d9be5edad1af447c5270f09dc33a9f961',
    '035ac98fa2538c9f12bcaff56de6d7c4bb58e7702d48476ddb49dc1104119b78',
    '0d4ceeb8a3deb041392df7a6ecd251f00a1033596f8840434131680044a22002',
    '4cb6f234c0c818309814b9ff14b912444be6e8080f97bbc46e982fee223fb746',
    'b409611876afa8ff64973957e7cd11a0d8848af15b28de3fe4e12f8358f7fb88',
    '38d5505714475f010c11dafe02f7d613b03f3b6de04369d59133c6816b3bf457',
    'f5153fdb4851590d7727263b25c04b8fafe3200df5e5eaebbd5c286af22cf46e',
    '4443a0523da33e4eb9e3cce2faf68531303ecc029dc2ddf11bdc96b08072eea8',
    '91a6413be4c70e94cd67874ea037f86cdf123d06e98d3652123e8a4dedea6722',
    'b1c60471c6ee0f4d450f936eea56ff02c41e44bee75468a3ee61dd13c44402d7',
    '57ee5aacb84f5dd524aeb875568e9f8754fbad437fb92589d13947cefdb59ebe',
    'ff50902752dc9a1b271cac01f4336fe1a9b709f07bd5fdfebb751ab91da92804'];
  next_scopes constant text[] := ARRAY[
    '9c853687f049163c14d1d723df54a8aa4436b2b525af25a69508cdece8f7030f',
    'f8f18059a459b557f3970bccea1a9da9f720fc9b0e830bdace9d416dfecac49b',
    'f7cfe07ae8d1c7b838b242a65111aaf5712b95ae4bf2fae0e9cfe15a98d96ff0',
    '9d01e1aac32ee616e62107e4c7c408fc96f7c54a39007844dd017d59e893f25b',
    '0c82ee3cc0a7b2060aed9f971f7f263ad1579e41faa16f077f3dd2b23cfe5e85',
    '8d94d9beb1c5a3901f80ea1cbf9ae2ceb3a770c9c0bb09d274ff278b5df6a976',
    '84980697476a64c3ab513048b9c04793d951ff7b6335124978ca1b506db663c8',
    '4de19f466087d3d3870b02dad84fbc3ff05879cc3ae8ebf3262fe1c1363fa62b',
    '040e9f8c95be54f20b70a121d4cf89fd438a2c5cca2810fcb788cbe9781a4ba0',
    '5955b9090807aafb4adb67bcb8cd6562165dc8ea49701ca79067c1a7eadff4ed',
    '4a791f87d79ab3576f848a8535ac915e08ae8d6f7162e5e3ba190c656492866c',
    '8de01e5cff4551b4c8b61ef3da9e21f7723cb6ce732097061f6b1e2e5075af68',
    'b6450ea24645868791288fd786f36fe0a05b0180d988fd6eb3deb0cf9a41b163',
    '70d199ee65fb551d822b5621e53c7eba3d2b006e53387e6f39f0548a60280cc0',
    '28f8f7f7e59cae2b093886b4ab74d1c1676c00ced7b871ec443a0f29b479a7d9',
    'd7425fb335ee993c9744a873a45b4af692136477aa6337055f3699d60b41eed5',
    '718cd599fb0000ce53a812b9778939a49bcffe447befe3d7e0c03052b14aefcd',
    'ff11b405a8ec3e19802ca636bf0fee29aeed54043037cebe00f71f8a02e22329',
    'ec41faa1c4c893d9793c1198594211e1cc89e853c238fde4358d77d79fb643be',
    '0a9cf9bb2d1c57b459f9848bb4d0c346de34876963684b42ab364fcadf446636',
    '481d163db988c9ca6d7eaff2a8aba0776de3b6f66ed9e02cb483d7d0a126c3ed',
    '40f26e6be15016e676851e92ae91a5c1498ad1fab23c7c9a315e02985f07f558',
    '06674a89e797bcc49f9fbaeaaff5d81cff9f5adec643542bb1e078b5f6e084e7',
    'eb2c50fd998cfcbb60bffb57b0ae14b3a48bebd64527aa396950ca1553ca0a5b',
    '3cdab6b3a62b51d41c33604cbe8ebe7c030c79aab15fbcbd0cda6bf50c9555b0'];
  source_commit constant text := '550c40c6083b0065059005cc69735e53f9ecd516';
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  changed integer;
  slot_cap constant integer := 22500;
  model_id constant text := 'meta/muse-glimmer-1.5';
  batches text[];
  inventory text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%'
    ORDER BY scope_sha256 FOR UPDATE;
  -- Commit the exact ordered prefix, batch, opening and remainder receipt
  -- identities from the private review. A changed sibling blocks this opening.
  WITH labels AS (
    SELECT 'CL'||lpad(i::text,3,'0') AS label FROM generate_series(0,29) AS seq(i)
  )
  SELECT array_agg(b.batch_id ORDER BY label COLLATE "C"),
         encode(sha256(convert_to(string_agg(label||'|'||b.batch_id||'|'||
           c.scope_sha256||'|'||h.scope_sha256, E'\n' ORDER BY label COLLATE "C"),'UTF8')), 'hex')
    INTO batches,inventory
    FROM labels
    JOIN arena_ops.approved_scopes c ON c.purpose=study||label||' canary'
    JOIN arena_ops.approved_scopes h ON h.purpose=study||label||' held'
    JOIN public.collection_batches b ON b.scenario_ids->>0=label||'-s1'
    JOIN public.collection_evaluation_rosters e USING(batch_id)
    WHERE c.slot_count=2 AND c.max_spend_microusd=45000
      AND h.slot_count=18 AND h.max_spend_microusd=405000
      AND b.mode='live' AND b.harness_commit='550c40c6083b0065059005cc69735e53f9ecd516'
      AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
      AND b.prices=jsonb_build_object(model_id,0)
      AND b.budgets=jsonb_build_object(model_id,22500)
      AND b.scenario_ids=(SELECT jsonb_agg(label||'-s'||j::text ORDER BY j) FROM generate_series(1,20) j)
      AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
      AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1'
      AND e.route_map=jsonb_build_object(model_id,'deepinfra/fp4')
      AND e.slot_caps=b.budgets AND e.canary_slots=ARRAY[0,1] AND e.max_unique_requests=64;

  IF cardinality(batches) IS DISTINCT FROM 30
     OR inventory IS DISTINCT FROM '08e2289aaeaea7dd1932ef19f75f7928185949f6faa0b9067a6b7d909e40377d'
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%')<>60
     OR EXISTS (SELECT FROM public.collection_batches b WHERE b.batch_id<>ALL(batches)
         AND (b.scenario_ids->>0)=ANY(ARRAY(SELECT 'CL'||lpad(n::text,3,'0')||'-s1'
                                            FROM generate_series(0,29) n)))
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
          WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(previous) AND enabled)<>35
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE study||'%' AND enabled
                AND scope_sha256<>ALL(previous||next_scopes))
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled)
          NOT IN (0,25)
     OR (SELECT count(*) FROM arena_ops.priority_audit JOIN arena_ops.approved_scopes USING(scope_sha256)
          WHERE purpose LIKE study||'%')<>35
     OR (SELECT count(DISTINCT p.scope_sha256) FROM arena_ops.priority_audit p
          JOIN arena_ops.approved_scopes a USING(scope_sha256) WHERE p.scope_sha256=ANY(previous)
           AND p.applied AND p.slot_count=a.slot_count AND p.changed_count=a.slot_count
           AND p.action_counts=jsonb_build_object('add',a.slot_count))<>35
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>150
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>150
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>150
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>150
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(batches))<>150
     OR EXISTS (SELECT FROM unnest(batches) AS t(bid)
                 WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
  THEN RAISE EXCEPTION 'CL prior windows or inventory differ'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     JOIN public.collection_selected_slots s ON s.batch_id=j.batch_id AND s.slot=j.slot
     WHERE j.batch_id=ANY(batches) AND (j.slot BETWEEN 0 AND 1 OR j.batch_id=ANY(batches[1:5]) AND j.slot BETWEEN 2 AND 19)
       AND s.work_rank=0 AND s.draw_cap=slot_cap AND j.attempt=1
       AND j.mode='live' AND j.harness_commit=source_commit AND j.model=model_id
       AND j.scenario_id=b.scenario_ids->>(j.slot::integer)
       AND j.status='accepted' AND j.finished_at IS NOT NULL AND j.artifact_sha256 IS NOT NULL
       AND j.quality='{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
       AND j.deepline_key_id IS NULL AND j.budget_microusd=slot_cap AND j.reward_rate_bps=13000
       AND c.request_id='eval-0' AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
       AND c.reserved_microusd BETWEEN 1 AND slot_cap
       AND bill.http_status=200 AND bill.cost_microusd BETWEEN 1 AND c.reserved_microusd
       AND public.collection_verified_generator_bill_v1(j.job_id)
           =jsonb_build_object('calls',1,'cost_microusd',bill.cost_microusd)
       AND j.price_microusd=public.collection_pool_target_v1(j.job_id)
       AND j.price_microusd=(bill.cost_microusd*j.reward_rate_bps+9999)/10000
       AND length(d.receipt->>'signature')>0 AND length(d.receipt->>'public_key')>0
       AND d.receipt#>>'{document,boot_id}'=d.boot::text
       AND d.receipt#>>'{document,standing_job}'=j.job_id::text
       AND d.receipt#>>'{document,standing_request}'=c.request_id
       AND d.receipt#>>'{document,provider}'=c.provider
       AND d.receipt#>>'{document,outcome}'='response'
       AND d.receipt#>>'{document,request_sha256}'=c.request_hash
       AND d.receipt#>>'{document,response_sha256}'=bill.response_hash
       AND d.receipt#>>'{document,response_status}'=bill.http_status::text
       AND d.receipt#>>'{document,generation_id}'=bill.provider_id;
  IF signed_jobs<>150 OR signed_slots<>150 OR generations<>150
     OR signed_digest IS DISTINCT FROM 'cf773041fb90de7b065b3be4614f00cb02db1703c587558750adf4fb0eee6ee1'
     OR provider_sum IS DISTINCT FROM 241489::bigint OR target_sum IS DISTINCT FROM 314006::bigint
  THEN RAISE EXCEPTION 'CL signed evidence, provider bill or target changed'; END IF;

  UPDATE arena_ops.approved_scopes SET enabled=true
   WHERE scope_sha256=ANY(next_scopes) AND NOT enabled AND purpose LIKE study||'%';
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF changed NOT IN (0,25) OR (SELECT count(*) FROM arena_ops.approved_scopes
        WHERE purpose LIKE study||'%' AND enabled)<>60
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE enabled AND scope_sha256=ANY(next_scopes))
          IS DISTINCT FROM 450::bigint
     OR (SELECT sum(max_spend_microusd) FROM arena_ops.approved_scopes
           WHERE enabled AND scope_sha256=ANY(next_scopes)) IS DISTINCT FROM 10125000::numeric
  THEN RAISE EXCEPTION 'CL release count or cap differs'; END IF;
END $opening$;
COMMIT;
