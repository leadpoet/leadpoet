-- A fresh read of an empty OpenRouter account now empties every key on it.
--
-- Balances are read per key, but OpenRouter credit belongs to the account. When
-- one key's fresh read showed the shared wallet at or below zero after in-flight
-- holds, sibling keys whose own reads were older stayed unknown (NULL). The
-- fallback payer then tried those siblings oldest first. Each failed with 402 and
-- sat out an hour before work reached another miner's funded key, and the cycle
-- repeated hourly. Those siblings now read 0, like the key that was read.
-- Accounts with money left, keys without any read, refusal handling, payer order
-- and every price, cap and reward are unchanged.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE empty_wallet_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

DO $patch$
DECLARE rooms regprocedure:='public.collection_provider_rooms_v1()'::regprocedure;
 room_src text; def text; room_meta jsonb;
 prior constant text:=$prior$ SELECT k.key_id,greatest(0,least(w.remaining,
       CASE WHEN k.shared_room IS NOT NULL THEN k.shared_room-w.shared_debit END,
       CASE WHEN k.key_room IS NOT NULL THEN k.key_room-public.collection_credit_debits_v1(ARRAY[k.key_id],k.observed_at) END))::bigint
 FROM public.collection_provider_credit k JOIN wallets w ON w.account=k.account
 WHERE k.observed_at>statement_timestamp()-interval '15 minutes'
$prior$;
 replacement constant text:=$replacement$ SELECT k.key_id,CASE WHEN k.observed_at>statement_timestamp()-interval '15 minutes' THEN greatest(0,least(w.remaining,
       CASE WHEN k.shared_room IS NOT NULL THEN k.shared_room-w.shared_debit END,
       CASE WHEN k.key_room IS NOT NULL THEN k.key_room-public.collection_credit_debits_v1(ARRAY[k.key_id],k.observed_at) END))::bigint
       ELSE 0::bigint END
 FROM public.collection_provider_credit k JOIN wallets w ON w.account=k.account
 -- A fresh read of an empty account also empties its keys with older reads.
 WHERE k.observed_at>statement_timestamp()-interval '15 minutes' OR w.remaining<=0
$replacement$;
BEGIN
 SELECT prosrc,pg_get_functiondef(rooms),to_jsonb(f)-'prosrc' INTO STRICT room_src,def,room_meta FROM pg_proc f
 WHERE oid=rooms AND proowner='lab_arena_owner'::regrole AND prosecdef AND provolatile='s';
 IF strpos(room_src,replacement)=0 THEN
   IF encode(sha256(convert_to(room_src,'UTF8')),'hex')<>'b330bf220f558cfc681cfa535dcf1bec9c63af4c955431b22443c4a55b92fec4'
      OR cardinality(string_to_array(room_src,prior))<>2
   THEN RAISE EXCEPTION 'unexpected provider balance contract'; END IF;
   EXECUTE replace(def,prior,replacement);
 END IF;
 IF (SELECT to_jsonb(f)-'prosrc' FROM pg_proc f WHERE oid=rooms) IS DISTINCT FROM room_meta
 THEN RAISE EXCEPTION 'funding function privileges changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.empty_wallet_schema_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.empty_wallet_schema_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $patch$;
COMMIT;
