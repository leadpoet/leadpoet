-- Cancel only the unissued draw of Poet 1252. Keep 1269, the 1270 hold,
-- the first selected draw, the failed job and the complete original audit.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $withdraw$
DECLARE
  bid constant text:='pool-0b62f29ac5bbbd32e514cec6d1f20b0433a73e140898891f9d4207a8f29d450a';
  opening constant text:='a05298f57e7d08255acd737c07d0d75f1e71d0f190057cf27ec671bc4b040157';
  prefix constant text:='Opus Decision 1252 (opus-decision-2026-12-28) wave 1 depth 1 claude-opus-5.6 part ';
  mdl constant text:='anthropic/claude-opus-5.6';
  active integer; removed integer; changed integer;
BEGIN
  -- Priority obtains scope locks before the native claim locks. Match its order.
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,prefix)
    ORDER BY scope_sha256 FOR UPDATE;
  PERFORM pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
  PERFORM pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
  PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

  -- Pin all 160 hashes from 1269. The only transition is opening enabled to disabled.
  SELECT count(*) INTO active FROM arena_ops.approved_scopes WHERE scope_sha256=opening AND enabled;
  IF (SELECT count(*)=160 AND count(*) FILTER (WHERE enabled)=active
         AND sum(slot_count)=3168 AND sum(max_spend_microusd)=608842080
         AND encode(sha256(convert_to(string_agg(scope_sha256,'' ORDER BY scope_sha256 COLLATE "C"),'UTF8')),'hex')
             ='02f575e541a418df0849bea952d42e23201f95358fb9bb0a0bca7c4eb8584699'
       FROM arena_ops.approved_scopes WHERE starts_with(purpose,prefix)) IS NOT TRUE
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
                    AND purpose=prefix||'1' AND slot_count=2 AND max_spend_microusd=384370)
     OR (SELECT count(*)=1 AND bool_and(x.scope_sha256=opening AND x.applied AND x.slot_count=2
              AND x.changed_count=2 AND x.action_counts='{"add":2}'::jsonb)
           FROM arena_ops.priority_audit x JOIN arena_ops.approved_scopes USING(scope_sha256)
          WHERE starts_with(purpose,prefix)) IS NOT TRUE
  THEN RAISE EXCEPTION '1252 scope or priority audit differs'; END IF;

  IF NOT EXISTS (SELECT FROM pg_proc
         WHERE oid='public.collection_evaluation_release_v1(text)'::regprocedure
           AND strpos(prosrc,bid)>0 AND strpos(prosrc,'probe_review_required')>0)
     OR NOT EXISTS (SELECT FROM pg_trigger t JOIN pg_proc f ON f.oid=t.tgfoid
         WHERE t.tgrelid='public.collection_jobs'::regclass AND t.tgname='collection_evaluation_job_guard'
           AND t.tgtype=7 AND t.tgenabled IN ('O','A') AND t.tgqual IS NULL
           AND t.tgfoid='public.collection_evaluation_job_guard_v1()'::regprocedure
           AND strpos(f.prosrc,bid)>0 AND strpos(f.prosrc,'1252 first signed receipt requires review')>0)
     OR EXISTS (SELECT FROM public.collection_evaluation_release_v1(bid)
                WHERE cardinality(eligible_slots)>0)
  THEN RAISE EXCEPTION '1252 original guard missing or work eligible'; END IF;

  IF NOT EXISTS (SELECT FROM public.collection_batches b JOIN public.collection_evaluation_rosters e USING(batch_id)
           WHERE b.batch_id=bid AND b.mode='live' AND b.harness_commit='97a3cd9813dc7eede867fd2a5c68a21872d9ca3d'
             AND jsonb_array_length(b.scenario_ids)=3168 AND jsonb_array_length(b.models)=3168
             AND b.scenario_ids->>0='OpusOriginalDecisionw1d1-s1' AND b.scenario_ids->>1='OpusOriginalDecisionw1d1-s2'
             AND b.models->>0=mdl AND b.models->>1=mdl AND e.canary_slots=ARRAY[0,1]
             AND e.route_map=jsonb_build_object(mdl,'google-vertex/global')
             AND b.budgets=e.slot_caps AND b.budgets=jsonb_build_object(mdl,192185))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots WHERE source_batch=bid OR successor_batch=bid)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=bid)<>1
     OR (SELECT count(*) FROM public.collection_calls c JOIN public.collection_jobs j USING(job_id) WHERE j.batch_id=bid)<>1
     OR (SELECT count(*)=1+active AND bool_and(slot IN (0,1) AND work_rank=0 AND draw_cap=192185)
         FROM public.collection_selected_slots WHERE batch_id=bid) IS NOT TRUE
  THEN RAISE EXCEPTION '1252 inventory differs'; END IF;

  IF NOT EXISTS (
    SELECT FROM public.collection_jobs j JOIN public.collection_selected_slots s USING(batch_id,slot)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_call_receipts r USING(job_id,request_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_settled_usage_credits a USING(job_id,request_id)
    WHERE j.batch_id=bid AND j.slot=0 AND j.attempt=1 AND j.status='failed' AND j.finished_at IS NOT NULL
      AND j.network='finney' AND j.netuid=71 AND j.mode='live' AND j.scenario_id='OpusOriginalDecisionw1d1-s1'
      AND j.model=mdl AND j.budget_microusd=192185 AND j.price_microusd=0 AND j.artifact_sha256 IS NULL
      AND j.reward_rate_bps=13000 AND c.request_id='eval-0' AND c.provider='openrouter'
      AND c.reserved_microusd=172040 AND c.key_id=j.openrouter_key_id
      AND r.http_status=200 AND r.cost_microusd=3108
      AND length(d.receipt->>'signature')>0 AND length(d.receipt->>'public_key')>0
      AND d.receipt#>>'{document,boot_id}'=d.boot::text
      AND d.receipt#>>'{document,standing_job}'=j.job_id::text
      AND d.receipt#>>'{document,standing_request}'=c.request_id
      AND d.receipt#>>'{document,provider}'=c.provider AND d.receipt#>>'{document,outcome}'='response'
      AND d.receipt#>>'{document,request_sha256}'=c.request_hash AND d.receipt#>>'{document,response_sha256}'=r.response_hash
      AND d.receipt#>>'{document,generation_id}'=r.provider_id AND d.receipt#>>'{document,response_status}'='200'
      AND a.key_id=c.key_id AND a.miner_hotkey=j.miner_hotkey AND a.source_epoch=27281
      AND a.cost_microusd=r.cost_microusd AND a.reward_microusd=4041 AND a.reward_rate_bps=j.reward_rate_bps)
  THEN RAISE EXCEPTION '1252 first settlement differs'; END IF;

  DELETE FROM public.collection_selected_slots s
    WHERE s.batch_id=bid AND s.slot=1 AND s.work_rank=0 AND s.draw_cap=192185
      AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot));
  GET DIAGNOSTICS removed=ROW_COUNT;
  UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256=opening AND enabled;
  GET DIAGNOSTICS changed=ROW_COUNT;
  IF removed<>active OR changed<>active
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE starts_with(purpose,prefix) AND enabled)
     OR (SELECT array_agg(slot) FROM public.collection_selected_slots WHERE batch_id=bid) IS DISTINCT FROM ARRAY[0]
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=bid)<>1
  THEN RAISE EXCEPTION '1252 withdrawal did not preserve exactly the issued draw'; END IF;
END $withdraw$;
COMMIT;
