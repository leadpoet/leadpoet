-- Owner-only recovery of a finished native run whose final database read failed.
-- The original interruption and its receipts remain immutable. A successful
-- replay uses the original job and the ordinary price, quote and weight guards.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE finalization_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE public.collection_verified_finalizations (
 job_id uuid PRIMARY KEY REFERENCES public.collection_jobs(job_id),
 interruption_sha256 text NOT NULL CHECK(interruption_sha256 ~ '^sha256:[0-9a-f]{64}$'),
 manifest_sha256 text NOT NULL CHECK(manifest_sha256 ~ '^sha256:[0-9a-f]{64}$' AND manifest_sha256<>interruption_sha256),
 training_status text NOT NULL CHECK(training_status IN ('accepted','code_rejected')),
 source_epoch bigint NOT NULL CHECK(source_epoch>0),
 target_microusd bigint NOT NULL CHECK(target_microusd>0),
 verified_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
ALTER TABLE public.collection_verified_finalizations OWNER TO lab_arena_owner;
ALTER TABLE public.collection_verified_finalizations ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_verified_finalizations FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
CREATE TRIGGER collection_finalization_immutable BEFORE UPDATE OR DELETE ON public.collection_verified_finalizations
 FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();

DO $guard$
DECLARE
 fn regprocedure:='public.collection_reward_job_guard_v1()'::regprocedure;
 body text; attrs jsonb;
 marker text:=$old$IF TG_OP<>'UPDATE' OR OLD.status<>'running' OR NEW.status<>'accepted'$old$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE p.oid=fn AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(body,marker))<>2 THEN RAISE EXCEPTION 'unexpected standing finalization predecessor'; END IF;
 EXECUTE replace(body,marker,$new$IF TG_OP<>'UPDATE' OR (
      OLD.status<>'running' AND NOT (OLD.status='failed' AND OLD.price_microusd=0
        AND OLD.accepted_epoch IS NULL AND OLD.finished_at=NEW.finished_at
        AND EXISTS(SELECT FROM public.collection_verified_finalizations a
          WHERE a.job_id=OLD.job_id AND a.interruption_sha256=OLD.artifact_sha256
            AND a.manifest_sha256=NEW.artifact_sha256 AND a.source_epoch=NEW.accepted_epoch
            AND a.training_status=NEW.quality->>'training_status'))
    ) OR NEW.status<>'accepted'$new$);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs THEN
  RAISE EXCEPTION 'changed standing guard authority';
 END IF;
END $guard$;

CREATE FUNCTION public.collection_apply_verified_finalization_v1() RETURNS trigger
 LANGUAGE plpgsql SET search_path=pg_catalog AS $$
DECLARE j public.collection_jobs; budget public.collection_epoch_capacity; actual bigint;
BEGIN
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 SELECT * INTO STRICT j FROM public.collection_jobs WHERE job_id=NEW.job_id FOR UPDATE;
 IF j.network<>'finney' OR j.netuid<>71 OR j.mode<>'live' OR j.batch_id !~ '^pool-[0-9a-f]{64}$'
    OR j.status<>'failed' OR j.artifact_sha256 IS DISTINCT FROM NEW.interruption_sha256
    OR j.price_microusd<>0 OR j.accepted_epoch IS NOT NULL OR j.finished_at IS NULL
    OR j.quality IS DISTINCT FROM '{}'::jsonb
    OR NOT EXISTS(SELECT FROM public.collection_governed_jobs g WHERE g.job_id=j.job_id
                  AND g.finished_epoch IS NOT NULL AND g.finished_epoch<=NEW.source_epoch)
 THEN RAISE EXCEPTION 'failed standing source mismatch'; END IF;
 actual:=public.collection_pool_target_v1(j.job_id);
 IF actual IS DISTINCT FROM NEW.target_microusd THEN RAISE EXCEPTION 'replayed target differs from original bill'; END IF;
 SELECT * INTO STRICT budget FROM public.collection_epoch_capacity ORDER BY epoch DESC LIMIT 1;
 IF NEW.source_epoch<>budget.epoch OR budget.validated_at<clock_timestamp()-interval '5 minutes'
    OR EXISTS(SELECT FROM public.lab_arena_accepted_weight_states WHERE network='finney' AND netuid=71 AND epoch>budget.epoch)
 THEN RAISE EXCEPTION 'current finalized funding epoch required'; END IF;
 UPDATE public.collection_jobs SET status='accepted',accepted_epoch=NEW.source_epoch,
    quality=jsonb_build_object('training_status',NEW.training_status,'payment_rule','verified_actual_cost_v1'),
    artifact_sha256=NEW.manifest_sha256 WHERE job_id=j.job_id RETURNING price_microusd INTO STRICT actual;
 IF actual IS DISTINCT FROM NEW.target_microusd OR public.collection_epoch_liability_v1(budget.epoch)>budget.target_limit_microusd
 THEN RAISE EXCEPTION 'verified finalization outside epoch capacity'; END IF;
 RETURN NULL;
END $$;
ALTER FUNCTION public.collection_apply_verified_finalization_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_apply_verified_finalization_v1() FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
CREATE TRIGGER collection_finalize_verified_job AFTER INSERT ON public.collection_verified_finalizations
 FOR EACH ROW EXECUTE FUNCTION public.collection_apply_verified_finalization_v1();
DO $$ BEGIN
 IF NOT (SELECT had_create FROM pg_temp.finalization_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.finalization_acl) THEN RAISE EXCEPTION 'changed schema privileges'; END IF;
END $$;
COMMIT;
