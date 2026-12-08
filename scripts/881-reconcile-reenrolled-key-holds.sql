-- Look up open charges on a revoked grant once the same hotkey re-enrolls the same key.
--
-- Key rows that share an OpenRouter fingerprint fund one provider account, so
-- the funding bound (831, 853) counts every family member's unresolved holds
-- against the live grant. Re-enrolling the same key, for example to sign the
-- 1.30x terms, revokes the old row. The pending feed (750) and billing subject
-- (746) then skip that row. Its holds could never be looked up or released and
-- kept reducing the live grant's room.
--
-- The existing watcher may now look up such a charge on the original account
-- with the original KMS-sealed credential, but only while the same hotkey holds
-- a live grant for the same key. Settlement itself is unchanged: an exact cost
-- through 746, or an aged 403/429 refusal at $0 through 877. A revoked key with
-- no live re-enrollment, a different hotkey's grant, a vault-sealed (lov1)
-- original and Deepline keep their existing behavior.
BEGIN;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SET LOCAL search_path=pg_catalog;

CREATE FUNCTION pg_temp.reenrolled_replace(id regprocedure, before text, after text)
RETURNS void LANGUAGE plpgsql AS $$
DECLARE src text; attrs jsonb;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT src,attrs FROM pg_proc p
  WHERE p.oid=id AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
 IF strpos(src,'reenrolled_original_key_v1')>0 THEN RETURN; END IF;
 IF cardinality(string_to_array(src,before))<>2 THEN RAISE EXCEPTION 'unexpected predecessor for %',id; END IF;
 EXECUTE replace(src,before,after);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=id) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'billing function attributes changed for %',id; END IF;
END $$;

DO $reenrolled$
BEGIN
 PERFORM pg_temp.reenrolled_replace('public.collection_pending_billing_v1(uuid,text)'::regprocedure,
$old$           WHERE k.key_id=c.key_id AND k.provider='openrouter' AND k.revoked_at IS NULL
             AND en.registration_id=j.registration_id AND en.miner_hotkey=j.miner_hotkey AND en.revoked_at IS NULL))$old$,
$new$           WHERE k.key_id=c.key_id AND k.provider='openrouter'
             AND en.registration_id=j.registration_id AND en.miner_hotkey=j.miner_hotkey
             AND ((k.revoked_at IS NULL AND en.revoked_at IS NULL)
                  OR (k.ciphertext_b64 NOT LIKE 'lov1.%' AND EXISTS (
                   -- reenrolled_original_key_v1: the same hotkey re-enrolled this exact key.
                   SELECT FROM public.collection_keys live
                   JOIN public.collection_registrations renewed ON renewed.registration_id=live.registration_id
                   WHERE live.provider=k.provider AND live.fingerprint=k.fingerprint
                     AND live.miner_hotkey=k.miner_hotkey AND renewed.miner_hotkey=k.miner_hotkey
                     AND live.revoked_at IS NULL AND renewed.revoked_at IS NULL)))))$new$);
 PERFORM pg_temp.reenrolled_replace('public.collection_billing_subject_v1(uuid,text)'::regprocedure,
$old$CASE WHEN r.cost_microusd IS NULL AND k.revoked_at IS NULL AND enrollment.revoked_at IS NULL$old$,
$new$CASE WHEN r.cost_microusd IS NULL AND ((k.revoked_at IS NULL AND enrollment.revoked_at IS NULL)
       OR (c.provider='openrouter' AND k.ciphertext_b64 NOT LIKE 'lov1.%' AND EXISTS (
        -- reenrolled_original_key_v1: the same hotkey re-enrolled this exact key.
        SELECT FROM public.collection_keys live
        JOIN public.collection_registrations renewed ON renewed.registration_id=live.registration_id
        WHERE live.provider=k.provider AND live.fingerprint=k.fingerprint
          AND live.miner_hotkey=k.miner_hotkey AND renewed.miner_hotkey=k.miner_hotkey
          AND live.revoked_at IS NULL AND renewed.revoked_at IS NULL)))$new$);
END $reenrolled$;

NOTIFY pgrst,'reload schema';
COMMIT;
