-- A refused OpenRouter key gets one recheck a week, and its next refusal stops it again.
--
-- Migration 901 gives a key that OpenRouter keeps refusing (HTTP 401) no room once it
-- has three refusals in the last 7 days. A key without work makes no new calls, so 7
-- days later its old refusals age out. It is then offered work again as if it had
-- never failed, and needs three more refusals before it stops. Key aa4f0377, last
-- refused 2026-12-03 20:36Z, would be offered work again on 2026-12-10.
--
-- Refusals now count from the key's last accepted call, at any age. The rest of 901's
-- test is unchanged: at least three refusals spanning at least 24 hours, while
-- OpenRouter accepted another key's call, and no verified credit reading after the
-- latest refusal. Seven days after its latest refusal, a refused key can take one job
-- again. That job is the recheck: an accepted call restores the key at once, and a
-- refused call (unbilled) stops it again for another 7 days. A verified credit
-- reading or a replacement grant still restores a key at once.
--
-- The gateway has no free check it could use instead. A vault-sealed (lov1.) key can
-- only be read through a lease. A KMS key's own key cannot read OpenRouter's credit
-- endpoint (the one healthy KMS key has no verified reading since 2026-11-30).
-- Payer order, priorities, prices, caps, consent and rewards are unchanged.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE refused_credential_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;
DO $patch$
DECLARE rooms regprocedure:='public.collection_provider_rooms_v1()'::regprocedure;
 room_src text; def text; room_meta jsonb;
 prior constant text:=$prior$ WHERE k.fingerprint=d.fingerprint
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
$prior$;
 replacement constant text:=$replacement$ WHERE k.fingerprint=d.fingerprint
 UNION
 -- A credential refused (401) for over a day while OpenRouter served other keys
 -- reads as empty for 7 days after its latest refusal. Refusals count from its last
 -- accepted call, so one more refusal after that week stops it again (904).
 SELECT refused.key_id FROM (
   SELECT c.key_id,max(c.created_at) latest FROM public.collection_call_receipts r
   JOIN public.collection_calls c USING(job_id,request_id)
   WHERE r.http_status=401 AND c.provider='openrouter' AND c.created_at>statement_timestamp()-interval '7 days'
   GROUP BY c.key_id) refused
 LEFT JOIN LATERAL (SELECT ok.created_at FROM public.collection_calls ok JOIN public.collection_call_receipts answer USING(job_id,request_id)
   WHERE ok.key_id=refused.key_id AND answer.http_status BETWEEN 200 AND 299
   ORDER BY ok.created_at DESC LIMIT 1) worked ON true
 CROSS JOIN LATERAL (SELECT min(c.created_at) since,count(*) refusals FROM public.collection_call_receipts r
   JOIN public.collection_calls c USING(job_id,request_id)
   WHERE r.http_status=401 AND c.key_id=refused.key_id AND c.created_at>coalesce(worked.created_at,'-infinity')) first
 WHERE first.refusals>=3 AND first.since<=refused.latest-interval '24 hours'
$replacement$;
BEGIN
 SELECT prosrc,pg_get_functiondef(rooms),to_jsonb(f)-'prosrc' INTO STRICT room_src,def,room_meta FROM pg_proc f
 WHERE oid=rooms AND proowner='lab_arena_owner'::regrole AND prosecdef AND provolatile='s';
 IF strpos(room_src,replacement)=0 THEN
   IF encode(sha256(convert_to(room_src,'UTF8')),'hex')<>'0e5425ab79a62af6e2bdb8b38d6bbff3a778ac0510ae807fb1b31339066d8ebc'
      OR cardinality(string_to_array(room_src,prior))<>2
   THEN RAISE EXCEPTION 'unexpected provider balance contract'; END IF;
   EXECUTE replace(def,prior,replacement);
 END IF;
 IF (SELECT to_jsonb(f)-'prosrc' FROM pg_proc f WHERE oid=rooms) IS DISTINCT FROM room_meta
 THEN RAISE EXCEPTION 'funding function privileges changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.refused_credential_schema_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.refused_credential_schema_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
NOTIFY pgrst,'reload schema';
COMMIT;
