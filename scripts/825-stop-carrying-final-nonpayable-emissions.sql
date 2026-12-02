-- Release only future *emission* capacity for a closed standing failure that
-- cannot enter verified finalization. Provider reservations are still owed
-- their normal exact-bill reconciliation, even when the grant was revoked.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='45s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
    fn regprocedure := 'public.collection_epoch_liability_v1(bigint)'::regprocedure;
    original text;
    attributes jsonb;
    effective_epoch bigint;
    old text := 'UNION SELECT job_id FROM public.collection_unsettled_standing_calls';
    replacement text := $eligibility$
  UNION SELECT u.job_id FROM public.collection_unsettled_standing_calls u
  WHERE NOT EXISTS (
    SELECT FROM public.collection_jobs j
    JOIN public.collection_governed_jobs g USING (job_id)
    JOIN public.collection_calls original ON (original.job_id,original.request_id)=(u.job_id,u.request_id)
      AND original.provider='openrouter' AND original.key_id=j.openrouter_key_id
    JOIN public.collection_call_receipts refused ON (refused.job_id,refused.request_id)=(original.job_id,original.request_id)
    JOIN public.lab_arena_accepted_weight_states w
      ON w.network=j.network AND w.netuid=j.netuid AND w.epoch=g.finished_epoch+1
    WHERE j.job_id=u.job_id AND p_epoch >= %s /* final_nonpayable_cutover */
      AND j.network='finney' AND j.netuid=71 AND j.mode='live'
      AND j.batch_id ~ '^pool-[0-9a-f]{64}$' AND j.status='failed'
      AND j.price_microusd=0 AND j.accepted_epoch IS NULL
      AND j.artifact_sha256 IS NULL AND j.quality='{}'::jsonb AND j.deepline_key_id IS NULL
      AND EXISTS (
        SELECT FROM public.collection_registrations en
        WHERE en.registration_id=j.registration_id AND en.miner_hotkey=j.miner_hotkey
          AND en.mode='live' AND en.consent#>>'{body,task_scope}'='sales_sandbox'
      )
      AND original.request_id ~ '^generate-[0-9]+$'
      AND refused.http_status BETWEEN 400 AND 599 AND refused.cost_microusd IS NULL
      AND refused.provider_id ~ '^gen-[A-Za-z0-9._:-]+$'
      -- A second original call could still settle or supply a detached completion.
      -- Keep multi-call jobs under the existing policy throughout reconciliation.
      AND NOT EXISTS (SELECT FROM public.collection_calls sibling
                      WHERE sibling.job_id=original.job_id AND sibling.request_id<>original.request_id)
      AND j.finished_at IS NOT NULL AND w.created_at>=j.finished_at
      AND g.budget_epoch<=g.finished_epoch AND g.finished_epoch<p_epoch
      AND w.state_doc#>>'{reward_basis,schema_version}'='leadpoet.collection.fixed_run_quotes.v1'
      AND w.state_doc#>>'{reward_basis,source_epoch}'=g.finished_epoch::text
      AND w.state_doc#>>'{signature,signature_b64}'<>''
      AND NOT EXISTS (SELECT FROM public.collection_verified_finalizations v WHERE v.job_id=j.job_id)
      AND NOT EXISTS (SELECT FROM public.collection_launch_reviews review WHERE review.job_id=j.job_id)
      AND NOT EXISTS (SELECT FROM public.collection_ranking_members ranked WHERE ranked.job_id=j.job_id)
  )$eligibility$;
BEGIN
    SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT original,attributes
    FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole
      AND p.prosecdef AND p.provolatile='s';
    IF strpos(original,'/* final_nonpayable_cutover */')>0 THEN RETURN; END IF;

    -- The recovery trigger requires a non-null original interruption hash on its
    -- immutable receipt and an exact match to the failed job. A stored artifact
    -- (even an unpriced or old one) must keep its emission reserve.
    IF NOT EXISTS (SELECT FROM pg_attribute
       WHERE attrelid='public.collection_verified_finalizations'::regclass
         AND attname='interruption_sha256' AND attnotnull AND NOT attisdropped)
       OR strpos(pg_get_functiondef('public.collection_apply_verified_finalization_v1()'::regprocedure),
                 'j.artifact_sha256 IS DISTINCT FROM NEW.interruption_sha256')=0
       OR strpos(pg_get_functiondef('public.collection_reward_job_guard_v1()'::regprocedure),
                 'a.interruption_sha256=OLD.artifact_sha256')=0
       OR cardinality(string_to_array(original,old))<>2 THEN
        RAISE EXCEPTION 'unexpected standing finalization or emission liability contract';
    END IF;

    -- Pin the first enforcement epoch once. Earlier policy calculations and all
    -- previously signed states retain the original accounting rules on replay.
    SELECT greatest(coalesce((SELECT max(epoch) FROM public.collection_epoch_capacity),0),
                    coalesce((SELECT max(epoch) FROM public.lab_arena_accepted_weight_states
                              WHERE network='finney' AND netuid=71),0)) INTO effective_epoch;
    EXECUTE replace(original,old,format(replacement,effective_epoch));
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attributes THEN
        RAISE EXCEPTION 'emission governor authority changed';
    END IF;
END
$migration$;
COMMIT;
