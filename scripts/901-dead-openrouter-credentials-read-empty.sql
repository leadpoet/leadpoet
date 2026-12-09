-- An OpenRouter key whose credential keeps being refused stops receiving work.
--
-- HTTP 401 means OpenRouter did not accept the key at all. The payer query skipped
-- such a key for one hour and then offered it work again. Three priority-1 keys that
-- have returned only 401 since December 1 were still picked about once an hour, each
-- pick a failed job whose reservation never settles. When no funded priority-1 key
-- was free, a dead priority-1 key also won the fallback ahead of a working
-- priority-0 key.
--
-- Such a key now reads as empty (room 0), as a key whose wallet refused a charge
-- already does, when all of these hold:
--   * it was refused (401) at least three times in the last 7 days;
--   * since its last success, its refusals span at least 24 hours;
--   * no credit reading of the key was taken after its latest refusal;
--   * OpenRouter accepted another key's call during that span, so the refusals are
--     about this credential and not a provider outage.
-- Both standing payer queries and the research payer queries skip a key with no
-- room, so work goes to the next healthy priority-1 key, then to priority 0. The
-- key stays empty until 7 days after its latest 401; its next assignment after that
-- rechecks it. A fresh credit reading also restores it, and a replacement grant
-- (collection-topup --replace-registration-id) has a new key that starts clean.
-- Fewer refusals, refusals within one day, or refusals during an outage keep the
-- existing one-hour pause. Priority order, prices, caps, consent and rewards are
-- unchanged.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE dead_credential_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $patch$
DECLARE rooms regprocedure:='public.collection_provider_rooms_v1()'::regprocedure;
 room_src text; def text; room_meta jsonb;
 prior constant text:=$prior$ WHERE k.fingerprint=d.fingerprint
 ) denied USING(key_id)
$prior$;
 replacement constant text:=$replacement$ WHERE k.fingerprint=d.fingerprint
 UNION
 -- A credential refused (401) for over a day while OpenRouter served other keys
 -- reads as empty for 7 days after its latest refusal.
 SELECT refused.key_id FROM (
   SELECT c.key_id,max(c.created_at) latest FROM public.collection_call_receipts r
   JOIN public.collection_calls c USING(job_id,request_id)
   WHERE r.http_status=401 AND c.provider='openrouter' AND c.created_at>statement_timestamp()-interval '7 days'
   GROUP BY c.key_id HAVING count(*)>=3) refused
 LEFT JOIN LATERAL (SELECT ok.created_at FROM public.collection_calls ok JOIN public.collection_call_receipts answer USING(job_id,request_id)
   WHERE ok.key_id=refused.key_id AND answer.http_status BETWEEN 200 AND 299
   ORDER BY ok.created_at DESC LIMIT 1) worked ON true
 CROSS JOIN LATERAL (SELECT min(c.created_at) since FROM public.collection_call_receipts r
   JOIN public.collection_calls c USING(job_id,request_id)
   WHERE r.http_status=401 AND c.key_id=refused.key_id AND c.created_at>coalesce(worked.created_at,'-infinity')) first
 WHERE first.since<=refused.latest-interval '24 hours'
   AND NOT EXISTS(SELECT FROM public.collection_provider_credit reading
     WHERE reading.key_id=refused.key_id AND reading.observed_at>refused.latest)
   AND EXISTS(SELECT FROM public.collection_keys other WHERE other.provider='openrouter' AND other.key_id<>refused.key_id
     AND EXISTS(SELECT FROM public.collection_calls served JOIN public.collection_call_receipts accepted USING(job_id,request_id)
       WHERE served.key_id=other.key_id AND served.created_at>first.since AND served.created_at<refused.latest
         AND accepted.http_status BETWEEN 200 AND 299))
 ) denied USING(key_id)
$replacement$;
BEGIN
 SELECT prosrc,pg_get_functiondef(rooms),to_jsonb(f)-'prosrc' INTO STRICT room_src,def,room_meta FROM pg_proc f
 WHERE oid=rooms AND proowner='lab_arena_owner'::regrole AND prosecdef AND provolatile='s';
 IF strpos(room_src,replacement)=0 THEN
   IF encode(sha256(convert_to(room_src,'UTF8')),'hex')<>'15e389e5dc14fbf64ff5d17e49fd09f57e91a7661e3c9fcce58cc5a69b1f6d51'
      OR cardinality(string_to_array(room_src,prior))<>2
   THEN RAISE EXCEPTION 'unexpected provider balance contract'; END IF;
   EXECUTE replace(def,prior,replacement);
 END IF;
 IF (SELECT to_jsonb(f)-'prosrc' FROM pg_proc f WHERE oid=rooms) IS DISTINCT FROM room_meta
 THEN RAISE EXCEPTION 'funding function privileges changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.dead_credential_schema_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.dead_credential_schema_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
