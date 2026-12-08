-- Let a miner raise an active standing grant's lifetime spending limit with one
-- new hotkey signature, without sending its provider keys again.
--
-- Every spending check reads collection_keys.daily_cap_microusd: the signed room
-- (collection_pool_available_v1, collection_clipped_signed_room_v1), research
-- room (collection_research_key_room_v1), funding candidates, call reservations
-- and the miner's statement. The vault opens the sealed keys with the original
-- signed enrollment and asks the gateway for every call, so it needs no change.
--
-- A raise is a signed lab_arena.collection.increase.v1 request naming the grant,
-- the limit the miner saw and the new limit. collection_increase_cap_v1 applies
-- it in one transaction:
--   * only to the enrolling hotkey's own active live grant, while the hotkey has
--     the owner coldkey it enrolled with and no open stored-prompt finding bars
--     the hotkey, its owner or the grant's keys (as at enrollment);
--   * only when every active key of the grant still has the limit the miner saw,
--     so a lost response, a retry or a second request cannot add twice;
--   * only to standing grants whose signed text the gateway lists as raisable
--     (none earns above the published multiplier) and without provider-inference
--     consent, whose signed total the vault enforces itself.
-- The same signed request sent again returns the original result. Consent, keys,
-- priority, terms, earlier jobs, spending and revocation are unchanged.
--
-- The trajectory export proves each standing job's limit from the original
-- signature. When a grant's limit differs from it, the export reads the grant's
-- signed raises in order and proves the raised limit the same way.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';

DO $raise_preflight$
BEGIN
  IF to_regclass('public.collection_registrations') IS NULL
     OR to_regclass('public.collection_keys') IS NULL
     OR to_regprocedure('public.collection_logging_barred_v1(text,text,text)') IS NULL THEN
    RAISE EXCEPTION 'standing spending-limit prerequisites are missing';
  END IF;
END
$raise_preflight$;

-- A new public table and function need schema CREATE for this migration only.
CREATE TEMP TABLE raise_limit_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE IF NOT EXISTS public.collection_cap_increases (
  increase_id uuid PRIMARY KEY,
  registration_id uuid NOT NULL REFERENCES public.collection_registrations,
  miner_hotkey text NOT NULL,
  from_microusd bigint NOT NULL,
  to_microusd bigint NOT NULL,
  signed_request jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  CONSTRAINT collection_cap_increase_amounts
    CHECK (from_microusd BETWEEN 1 AND 10000000000 AND to_microusd>from_microusd AND to_microusd<=10000000000),
  -- Limits only rise, so each grant's raises form one chain from its signed limit.
  CONSTRAINT collection_cap_increase_once UNIQUE (registration_id,from_microusd)
);
ALTER TABLE public.collection_cap_increases OWNER TO lab_arena_owner;
ALTER TABLE public.collection_cap_increases ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_cap_increases
  FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE OR REPLACE FUNCTION public.collection_increase_cap_v1(
  p_id uuid, p_registration uuid, p_hotkey text, p_owner text, p_mode text,
  p_from bigint, p_to bigint, p_request jsonb, p_terms text[])
RETURNS jsonb
LANGUAGE plpgsql
VOLATILE
SECURITY DEFINER
SET search_path=pg_catalog
AS $raise$
DECLARE
  grant_row public.collection_registrations%ROWTYPE;
  earlier public.collection_cap_increases%ROWTYPE;
  limits bigint[];
BEGIN
  IF p_id IS NULL OR p_mode IS DISTINCT FROM 'live' OR p_from IS NULL OR p_to IS NULL
     OR p_from<1 OR p_to<=p_from OR p_to>10000000000
     OR p_request->>'hotkey' IS DISTINCT FROM p_hotkey
     OR p_request#>>'{body,registration_id}' IS DISTINCT FROM p_registration::text
     OR (p_request#>>'{body,spend_limit_microusd}')::bigint IS DISTINCT FROM p_from
     OR (p_request#>>'{body,new_spend_limit_microusd}')::bigint IS DISTINCT FROM p_to THEN
    RETURN jsonb_build_object('error','collection_request_invalid');
  END IF;
  -- Taken before the grant's row lock, in the order a stored-prompt report takes them.
  PERFORM pg_advisory_xact_lock_shared(hashtextextended('collection_logging_findings',0));
  SELECT * INTO grant_row FROM public.collection_registrations
   WHERE registration_id=p_registration AND miner_hotkey=p_hotkey AND mode=p_mode FOR UPDATE;
  IF NOT FOUND THEN RETURN jsonb_build_object('error','registration_unknown'); END IF;

  -- The same signed request after a lost response is acknowledged, never applied twice.
  SELECT * INTO earlier FROM public.collection_cap_increases WHERE increase_id=p_id;
  IF FOUND THEN
    IF (earlier.registration_id,earlier.miner_hotkey,earlier.from_microusd,earlier.to_microusd)
       =(p_registration,p_hotkey,p_from,p_to) THEN
      RETURN jsonb_build_object('status','increased','registration_id',p_registration,
                                'spend_limit_microusd',p_to);
    END IF;
    RETURN jsonb_build_object('error','collection_request_invalid');
  END IF;

  IF grant_row.revoked_at IS NOT NULL THEN
    RETURN jsonb_build_object('error','collection_cap_increase_revoked');
  END IF;
  IF grant_row.owner_coldkey IS DISTINCT FROM p_owner THEN
    RETURN jsonb_build_object('error','collection_cap_increase_owner_changed');
  END IF;
  -- An open stored-prompt finding bars added funding here just as it bars enrollment.
  IF public.collection_logging_barred_v1(p_hotkey,p_owner,NULL) OR EXISTS (
       SELECT FROM public.collection_keys k
        WHERE k.registration_id=p_registration AND k.revoked_at IS NULL
          AND public.collection_logging_barred_v1(p_hotkey,p_owner,k.fingerprint)) THEN
    RETURN jsonb_build_object('error','collection_logging_barred');
  END IF;
  IF grant_row.consent#>>'{body,task_scope}' NOT IN ('sales_sandbox','live_gtm_research')
     OR grant_row.consent->'body' ? 'provider_inference_consent'
     OR NOT coalesce(grant_row.consent#>>'{body,terms_sha256}'=ANY(p_terms),false) THEN
    RETURN jsonb_build_object('error','collection_cap_increase_unavailable');
  END IF;

  SELECT array_agg(daily_cap_microusd) INTO limits FROM (
    SELECT daily_cap_microusd FROM public.collection_keys
     WHERE registration_id=p_registration AND revoked_at IS NULL ORDER BY key_id FOR UPDATE) active;
  IF limits IS NULL THEN
    RETURN jsonb_build_object('error','collection_cap_increase_revoked');
  END IF;
  IF EXISTS (SELECT FROM unnest(limits) seen WHERE seen<>p_from) THEN
    RETURN jsonb_build_object('error','collection_cap_changed');
  END IF;

  UPDATE public.collection_keys SET daily_cap_microusd=p_to
   WHERE registration_id=p_registration AND revoked_at IS NULL;
  INSERT INTO public.collection_cap_increases
    (increase_id,registration_id,miner_hotkey,from_microusd,to_microusd,signed_request)
  VALUES (p_id,p_registration,p_hotkey,p_from,p_to,p_request);
  RETURN jsonb_build_object('status','increased','registration_id',p_registration,
                            'spend_limit_microusd',p_to);
END
$raise$;
ALTER FUNCTION public.collection_increase_cap_v1(uuid,uuid,text,text,text,bigint,bigint,jsonb,text[])
  OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_increase_cap_v1(uuid,uuid,text,text,text,bigint,bigint,jsonb,text[])
  FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_increase_cap_v1(uuid,uuid,text,text,text,bigint,bigint,jsonb,text[])
  TO lab_arena_service;

-- The signed raises of the given grants, oldest first, for the trajectory export.
CREATE OR REPLACE FUNCTION public.collection_cap_increases_v1(p_registrations uuid[])
RETURNS jsonb
LANGUAGE sql
STABLE
SECURITY DEFINER
SET search_path=pg_catalog
AS $raises$
  SELECT coalesce(jsonb_object_agg(registration_id,raises),'{}'::jsonb) FROM (
    SELECT i.registration_id,jsonb_agg(i.signed_request ORDER BY i.from_microusd) raises
      FROM public.collection_cap_increases i
     WHERE i.registration_id=ANY(p_registrations)
     GROUP BY i.registration_id) grants
$raises$;
ALTER FUNCTION public.collection_cap_increases_v1(uuid[]) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_cap_increases_v1(uuid[]) FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_cap_increases_v1(uuid[]) TO lab_arena_service;

DO $raise_restore_acl$
BEGIN
  IF NOT (SELECT had_create FROM pg_temp.raise_limit_schema_acl) THEN
    REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
  END IF;
  IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
     IS DISTINCT FROM (SELECT nspacl FROM pg_temp.raise_limit_schema_acl) THEN
    RAISE EXCEPTION 'unexpected schema privileges';
  END IF;
END
$raise_restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
