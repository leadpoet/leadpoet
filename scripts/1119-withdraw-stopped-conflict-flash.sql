-- Card 570. Two signed, unpriced 429s stopped the optional Mistral Flash
-- arm. Aging a reservation must not revive a selected draw. As in 1115,
-- remove only the unissued selections. Close the partial CDF01 tail and
-- untouched CDF02..12 grants. Preserve the issued pair, bills, reservations,
-- audit history, opening and every other route. Never select or retry.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

CREATE TEMP TABLE stopped_flash (
  prefix text PRIMARY KEY, bid text UNIQUE NOT NULL, pair text UNIQUE NOT NULL, tail text UNIQUE NOT NULL
) ON COMMIT DROP;
INSERT INTO pg_temp.stopped_flash VALUES
    ('CDF01','pool-a74c98360446d697230a960c6ac5d18ac8c7c937217fc795a2fd61ba6dfaae2d','0562c926efc06e91fc21b83bd336c07c692615d378baeb222e88d7da13681e53',
     'ac6559141860a3567259974933fec366ca9ccb61064a760dbff39182a397bdfd'),
    ('CDF02','pool-d41acde56f85c8513e8c9e436b4cbb66b87913c4d55db6a06075905d8925fc3c','c903b5c7b8dc19635119c6dd1a9055bb8039f229aba94539beadd894e18ac77c',
     'b0e9e0b8f41c6ebd38a4d4e5d5e2bb9831ce1daa31789ed89c66936c4a410614'),
    ('CDF03','pool-67bcee4668650e641eed070d18afb7ad9de73e5a9d0aead9da4e96e1280fcf62','cacd8285102eb5a26a8f0d0436d61b39fa963a0cbb6a569fadffe1a9fc378783',
     '04b1b45d97af333c26e74930cd021597afb1501de90bd423d10e1e45b4068389'),
    ('CDF04','pool-d2d972f67fd0d490134c77f5576217d8086ac6ad22a56609aa70d56193266aba','e988e6377417eba96e042913069d5e21b83c6d73c31151f7db26a0352183a3eb',
     '73512d78f90ee3a8eb15770b0515552c1d8a2c301b7d809ebb62f73f2e331a32'),
    ('CDF05','pool-8a8e1c7274779d150d4af32beeedd915f257ab13fa117cbead9763250cc62c9d','c7b8ab50a04a0c61436cc7f5bad466c1cd3251e737f6407614f01d77713a7a91',
     '522b39a08881a73a12532928661e3f2f7cb915140b5feb254b40e3eed0d0c61b'),
    ('CDF06','pool-76b45f1934d0952a31cf85ab031c29fdabacb17bccddd17991a15c59521d33f4','746c401199ad3eb5269529f4c37421e3d078646d445f2d7b722eb81373cbde3b',
     '160efd4033ba30fcb6b699c4d8e3686b030e355f919be318db993f50739b3e10'),
    ('CDF07','pool-509c410a40b67188b7e4dbfc6888c7145b80b78c19933c49bf35ad0a9b0f5045','e9ce0cc2eed263735be1b73fd1760446c9147d3944b55301f8d63b9b3dbd90f1',
     '1a53c160a114ed4215267745385ce60e43286b556aadd72e5690a4dcfeb50e23'),
    ('CDF08','pool-70af95af74b04787b0d3de01e44d508d1cedc986e3aaa279ac4b0e05b8d140b2','4e1b86d0d1dc7ee95982558b7e50c33e2bfbf1313e80181da98afdeb47d5f075',
     'edec958cccd60b2c87501a8271e3fdf5b867163dfce3a74c8bcfcdbae1da60b3'),
    ('CDF09','pool-182ea4b758ed736f0e0ac72976cd74ec8c13a7a8511e6da58678c9c365fc40e9','f931cffbefedbc6660009c4a3f0f424b04c6a7f4251aa7990312663223507f08',
     '57fb45dcc8aa96a97893fcbd27ef37ea245e2691f876e0c2397437017d3c9fed'),
    ('CDF10','pool-e399c8585ceba88b6db5d13fb05e9c03ff18f85e64d0b60ee55ae9919b033c39','f229a9881df12dc7d8df9a6b4a7c0c1ace071c12ab66e63fc2dd1800cc8955cb',
     '6967e5826e014d6849f9b48f4f9d593fcde4e7aa23f2d1bcd4514f2cf6abfcf5'),
    ('CDF11','pool-8524b4d7e69ed4240d359ea6994bb22f7067beca0f904e99a6f30ee08a3917f0','0ea5708ace9851d78b85bd8c6aca76304e9f8f796aeba19ef309370bdd771780',
     '693c76e4a5091a468bd833b238f6b53817a56722d0bb3628e5d24650fe9770e8'),
    ('CDF12','pool-8f8fa71646bad56e50e2510980c3ccbc71e3aaa48a8c4e885c2ec25db9be8fb9','ac652b773cabd1a612808452218c21f7379c828b90d47b7dbab87ddb0a87d810',
     '588ee774a7e86d941f95ce23775647cc6d95e21969656ab27b5dbe6003431a18');

DO $withdraw$
DECLARE
  study constant text := 'Commercial conflict (commercial-conflict-2026-12-23)';
  source_commit constant text := 'e25721111fd045e45e49e15e7c8978803ff5d4cf';
  mdl constant text := 'mistralai/mistral-5-flash';
  wave text; ids text[]; closing text[]; active integer; removed integer; changed integer;
BEGIN
  SELECT bid INTO STRICT wave FROM pg_temp.stopped_flash WHERE prefix='CDF01';
  SELECT array_agg(bid) INTO ids FROM pg_temp.stopped_flash;
  SELECT array_agg(scope) INTO closing FROM (
     SELECT pair AS scope FROM pg_temp.stopped_flash WHERE bid<>wave
     UNION ALL SELECT tail FROM pg_temp.stopped_flash
  ) target;

  -- Match the priority operator's row-before-claim lock order. Finish both
  -- native claim locks before rechecking any issued or selected positions.
  PERFORM 1 FROM arena_ops.approved_scopes a
    WHERE a.scope_sha256 IN (SELECT pair FROM pg_temp.stopped_flash UNION ALL SELECT tail FROM pg_temp.stopped_flash)
    ORDER BY a.scope_sha256 FOR UPDATE;
  PERFORM pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
  PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

  SELECT count(*) INTO active FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(closing) AND enabled;
  IF cardinality(closing)<>23 OR active NOT IN (0,23)
     OR (SELECT count(DISTINCT w.scope) FROM pg_temp.stopped_flash p
         CROSS JOIN LATERAL (VALUES (p.pair,1,2),(p.tail,2,18)) w(scope,part,n)
         JOIN arena_ops.approved_scopes a ON a.scope_sha256=w.scope
         WHERE a.purpose=format('%s %s %s window %s',study,p.prefix,substr(p.bid,6,12),w.part)
           AND a.slot_count=w.n AND a.max_spend_microusd=w.n*6000
           AND a.enabled=(active=23 OR (p.bid=wave AND w.part=1))
           AND (SELECT count(*) FROM arena_ops.priority_audit x WHERE x.scope_sha256=w.scope)=(p.bid=wave)::int
           AND (p.bid<>wave OR EXISTS (SELECT FROM arena_ops.priority_audit x WHERE x.scope_sha256=w.scope
             AND x.applied AND x.slot_count=w.n AND x.changed_count=w.n
             AND x.action_counts=jsonb_build_object('add',w.n))))<>24
  THEN RAISE EXCEPTION '570 Flash grant or selection audit drift'; END IF;

  IF (SELECT count(*) FROM pg_temp.stopped_flash p JOIN public.collection_batches b ON b.batch_id=p.bid
       JOIN public.collection_evaluation_rosters e USING(batch_id)
       WHERE b.mode='live' AND b.harness_commit=source_commit
         AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
         AND b.scenario_ids=(SELECT jsonb_agg(p.prefix||'-s'||i ORDER BY i) FROM generate_series(1,20) n(i))
         AND b.models=(SELECT jsonb_agg(mdl) FROM generate_series(1,20))
         AND b.prices=jsonb_build_object(mdl,0) AND b.budgets=jsonb_build_object(mdl,6000)
         AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1' AND e.canary_slots=ARRAY[0,1]
         AND e.route_map=jsonb_build_object(mdl,'mistral/zdr') AND e.slot_caps=b.budgets
         AND e.max_unique_requests=64)<>12
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(ids) OR successor_batch=ANY(ids))
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(ids))<>8
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id)
          WHERE batch_id=ANY(ids))<>8
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))
          <>(CASE WHEN active=23 THEN 20 ELSE 8 END)
     OR EXISTS (SELECT FROM public.collection_selected_slots s WHERE s.batch_id=ANY(ids)
                AND (s.batch_id<>wave OR s.slot NOT BETWEEN 0 AND 19 OR s.work_rank<>0 OR s.draw_cap<>6000))
  THEN RAISE EXCEPTION '570 Flash roster, issued jobs or selection drift'; END IF;

  -- Require six verified deliveries and both original unpriced errors
  -- on the exact eight issued coordinates. Never infer a zero charge.
  IF (SELECT count(DISTINCT j.slot) FROM public.collection_jobs j
       JOIN public.collection_selected_slots s USING(batch_id,slot)
       JOIN public.collection_calls c ON c.job_id=j.job_id AND c.request_id='eval-0'
       JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
       JOIN public.collection_vault_dispatches d ON (d.job_id,d.request_id)=(c.job_id,c.request_id)
      WHERE j.batch_id=wave AND j.slot BETWEEN 0 AND 7 AND j.attempt=1
        AND j.mode='live' AND j.harness_commit=source_commit AND j.scenario_id='CDF01-s'||(j.slot+1)
        AND j.model=mdl AND j.budget_microusd=6000 AND j.reward_rate_bps=13000
        AND j.finished_at IS NOT NULL AND j.deepline_key_id IS NULL
        AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id AND c.reserved_microusd BETWEEN 1 AND 6000
        AND length(d.receipt->>'signature')>0 AND length(d.receipt->>'public_key')>0
        AND d.receipt#>>'{document,boot_id}'=d.boot::text
        AND d.receipt#>>'{document,standing_job}'=j.job_id::text
        AND d.receipt#>>'{document,standing_request}'=c.request_id
        AND d.receipt#>>'{document,provider}'=c.provider AND d.receipt#>>'{document,outcome}'='response'
        AND d.receipt#>>'{document,request_sha256}'=c.request_hash
        AND d.receipt#>>'{document,response_sha256}'=r.response_hash
        AND d.receipt#>>'{document,response_status}'=r.http_status::text
        AND CASE WHEN j.slot IN (6,7) THEN
             r.http_status=429 AND r.cost_microusd IS NULL
             AND j.status IN ('failed','rejected') AND j.price_microusd=0
            ELSE r.http_status=200 AND r.cost_microusd BETWEEN 1 AND c.reserved_microusd
             AND j.status='accepted' AND j.artifact_sha256 IS NOT NULL
             AND public.collection_verified_generator_bill_v1(j.job_id)
                 =jsonb_build_object('calls',1,'cost_microusd',r.cost_microusd)
             AND j.price_microusd=public.collection_pool_target_v1(j.job_id)
            END)<>8
  THEN RAISE EXCEPTION '570 Flash signed deliveries or unpriced 429s differ'; END IF;

  DELETE FROM public.collection_selected_slots s
   WHERE s.batch_id=wave AND s.slot BETWEEN 8 AND 19 AND s.work_rank=0 AND s.draw_cap=6000
     AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot));
  GET DIAGNOSTICS removed=ROW_COUNT;
  UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256=ANY(closing) AND enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF removed<>(CASE WHEN active=23 THEN 12 ELSE 0 END) OR changed<>active
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(closing) AND enabled)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))<>8
     OR EXISTS (SELECT FROM public.collection_selected_slots s WHERE s.batch_id=ANY(ids)
                 AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)))
  THEN RAISE EXCEPTION '570 Flash must withdraw only twelve unused slots and close twenty-three grants'; END IF;
END $withdraw$;
COMMIT;
