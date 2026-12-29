-- Digest-only transport. No provider call, payer assignment, priced slot or reward.
-- Disabled until a reviewed owner registration supplies the immutable manifest pin.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='20s';
CREATE TEMP TABLE excluded_delivery_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE public.collection_excluded_delivery (
 study text PRIMARY KEY CHECK(study='sn71-glimmer-delivery-2026-12-29'),
 manifest_sha256 text NOT NULL UNIQUE CHECK(manifest_sha256 ~ '^[0-9a-f]{64}$'),
 issue_until timestamptz NOT NULL CHECK(isfinite(issue_until)),
 claim jsonb,
 receipt_sha256 text CHECK(receipt_sha256 ~ '^[0-9a-f]{64}$'),
 redeemed_at timestamptz,
 CHECK ((receipt_sha256 IS NULL)=(redeemed_at IS NULL)),
 CHECK (receipt_sha256 IS NULL OR claim IS NOT NULL)
);
ALTER TABLE public.collection_excluded_delivery OWNER TO lab_arena_owner;
ALTER TABLE public.collection_excluded_delivery ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.collection_excluded_delivery FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE FUNCTION public.collection_excluded_delivery_v1(p_action text, p_pin text, p_receipt text)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog SET lock_timeout='2s' AS $delivery$
DECLARE
 entry public.collection_excluded_delivery;
 available bigint;
 provider bigint;
 current_epoch bigint;
 opened bigint;
BEGIN
 IF p_pin IS NULL OR p_pin !~ '^[0-9a-f]{64}$' OR p_action IS NULL
    OR p_action NOT IN ('status','issue','redeem')
    OR (p_action='redeem' AND (p_receipt IS NULL OR p_receipt !~ '^[0-9a-f]{64}$'))
    OR (p_action<>'redeem' AND p_receipt IS NOT NULL)
 THEN RAISE EXCEPTION 'invalid delivery scope'; END IF;
 IF p_action='status' THEN
   SELECT * INTO STRICT entry FROM public.collection_excluded_delivery WHERE manifest_sha256=p_pin;
 ELSE
   SELECT * INTO STRICT entry FROM public.collection_excluded_delivery WHERE manifest_sha256=p_pin FOR UPDATE;
 END IF;
 IF p_action='issue' THEN
   IF entry.claim IS NOT NULL OR entry.issue_until<=clock_timestamp()
   THEN RAISE EXCEPTION 'spent or expired delivery authorization'; END IF;
   -- Same serialization, current signed grant room and post-buffer epoch room as a native claim.
   -- Do not accept the normal fallback to unknown provider room. Prove positive capacity.
   IF NOT pg_try_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0)) THEN
     RAISE EXCEPTION 'busy: no authority spent';
   END IF;
   SELECT max(epoch) INTO current_epoch FROM public.collection_epoch_capacity;
   SELECT public.collection_clipped_signed_room_v1(c.key_id,c.provider_room)
     INTO provider
   FROM public.collection_funding_candidates_v1(NULL) c
   JOIN public.collection_keys k USING(key_id)
   JOIN public.collection_registrations r USING(registration_id)
   WHERE k.ciphertext_b64 LIKE 'lov1.%' AND c.provider_room>0
     AND public.collection_standing_grant_rate_bps_v1(r.consent#>>'{body,terms_sha256}')=13000
     AND public.collection_clipped_signed_room_v1(c.key_id,c.provider_room)>0 LIMIT 1;
   available:=public.collection_research_room_v1(current_epoch);
   IF coalesce(available,0)<=0 OR coalesce(provider,0)<=0
      OR entry.issue_until<=clock_timestamp()
   THEN RAISE EXCEPTION 'no current funded capacity or expired delivery authority'; END IF;
   opened:=floor(extract(epoch FROM clock_timestamp()))::bigint;
   UPDATE public.collection_excluded_delivery SET claim=jsonb_build_object(
       'manifest_sha256',p_pin,'claim_id',encode(sha256(uuid_send(gen_random_uuid())),'hex'),
       'epoch',current_epoch,'opens',opened,'expires',opened+600,
       'research_room_microusd',available,'provider_room_microusd',provider)
    WHERE manifest_sha256=p_pin AND claim IS NULL RETURNING * INTO STRICT entry;
 ELSIF p_action='redeem' THEN
   -- The operator verifies both signatures and all twelve timely receipts before this
   -- one-way transition. Late reconciliation does not reopen delivery.
   UPDATE public.collection_excluded_delivery SET receipt_sha256=p_receipt,redeemed_at=clock_timestamp()
    WHERE manifest_sha256=p_pin AND claim IS NOT NULL AND receipt_sha256 IS NULL
    RETURNING * INTO STRICT entry;
 END IF;
 RETURN jsonb_build_object('state',CASE WHEN entry.receipt_sha256 IS NOT NULL THEN 'redeemed'
                                       WHEN entry.claim IS NOT NULL THEN 'issued'
                                       WHEN entry.issue_until<=clock_timestamp() THEN 'expired' ELSE 'ready' END,
                           'claim',entry.claim,'receipt_sha256',entry.receipt_sha256);
END
$delivery$;
ALTER FUNCTION public.collection_excluded_delivery_v1(text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_excluded_delivery_v1(text,text,text)
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.collection_excluded_delivery_v1(text,text,text) TO lab_arena_service;

DO $restore$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.excluded_delivery_acl) THEN
   REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
   IS DISTINCT FROM (SELECT nspacl FROM pg_temp.excluded_delivery_acl)
 THEN RAISE EXCEPTION 'public schema authority changed'; END IF;
END
$restore$;
NOTIFY pgrst, 'reload schema';
COMMIT;
