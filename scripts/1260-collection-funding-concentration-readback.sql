-- Read-only aggregate for the collection watch: does one provider billing account
-- pay for almost all work, and has any other account recently shown funds?
-- Return counts only, never an account, key, hotkey or registration identifier.
--
-- A backup must pass the payer rules that collection_governed_claim_v1 applies to
-- ranked evaluation work. collection_funding_candidates_v1 (807, 854, 882) already
-- holds the shared ones: live active grant and key, sales_sandbox scope, known
-- terms, no recent 401/402. Two rules exist only inside the claim and are repeated
-- here: a vaulted key (863) and a 1.30x grant (882). Room uses the claim's own
-- bounded read (837). Nothing here polls a provider or changes who pays.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
CREATE TEMP TABLE funding_watch_schema_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE OR REPLACE FUNCTION public.collection_funding_concentration_v1() RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $funding$
WITH owners AS MATERIALIZED (
 -- Every live job belongs to a live registration's hotkey. Going through it lets
 -- collection_owner_recent(miner_hotkey,created_at) bound the read to one day.
 SELECT DISTINCT miner_hotkey FROM public.collection_registrations WHERE mode='live'
), starts AS MATERIALIZED (
 SELECT j.openrouter_key_id AS key_id,count(*) AS n
 FROM owners o JOIN public.collection_jobs j ON j.miner_hotkey=o.miner_hotkey
 WHERE j.created_at>=statement_timestamp()-interval '24 hours'
   AND j.mode='live' AND j.network='finney' AND j.netuid=71 AND j.openrouter_key_id IS NOT NULL
 GROUP BY j.openrouter_key_id
), accounts AS MATERIALIZED (
 SELECT p.account,sum(s.n)::bigint AS n
 FROM starts s LEFT JOIN public.collection_provider_credit p USING(key_id) GROUP BY p.account
), largest AS MATERIALIZED (
 -- After an idle day, compare against the account that paid for the latest start.
 SELECT coalesce(
  (SELECT a.account FROM accounts a WHERE a.account IS NOT NULL ORDER BY a.n DESC,a.account LIMIT 1),
  (SELECT recent.account FROM owners o CROSS JOIN LATERAL (
     SELECT p.account,j.created_at FROM public.collection_jobs j
     JOIN public.collection_provider_credit p ON p.key_id=j.openrouter_key_id
     WHERE j.miner_hotkey=o.miner_hotkey AND j.mode='live' AND j.network='finney' AND j.netuid=71
       AND p.account IS NOT NULL
     ORDER BY j.created_at DESC LIMIT 1) recent
   ORDER BY recent.created_at DESC,recent.account LIMIT 1)) AS account
), grants AS MATERIALIZED (
 -- Apply the cheap rules before reading any grant's ledger.
 SELECT c.key_id,c.provider_room,p.account
 FROM public.collection_funding_candidates_v1(NULL) c
 JOIN public.collection_keys k ON k.key_id=c.key_id
 JOIN public.collection_registrations r ON r.registration_id=k.registration_id
 JOIN public.collection_provider_credit p ON p.key_id=c.key_id
 WHERE k.ciphertext_b64 LIKE 'lov1.%'
   AND public.collection_standing_grant_rate_bps_v1(r.consent#>>'{body,terms_sha256}')=13000
   AND p.account IS NOT NULL AND p.account IS DISTINCT FROM (SELECT account FROM largest)
   AND c.provider_room IS DISTINCT FROM 0
), backups AS MATERIALIZED (
 -- An unknown provider balance still qualifies, as in the claim's fallback; ask
 -- only whether any signed limit is left.
 SELECT DISTINCT g.account FROM grants g
 WHERE public.collection_clipped_signed_room_v1(g.key_id,coalesce(g.provider_room,1))>0
), reading AS (
 SELECT p.observed_at,p.account_room FROM public.collection_provider_credit p
 JOIN backups b ON b.account=p.account ORDER BY p.observed_at DESC,p.key_id LIMIT 1
)
SELECT jsonb_build_object(
 'starts_24h',(SELECT coalesce(sum(n),0)::bigint FROM accounts),
 'unattributed_24h',(SELECT coalesce(sum(n),0)::bigint FROM accounts WHERE account IS NULL),
 'accounts_24h',(SELECT count(*) FROM accounts WHERE account IS NOT NULL),
 'top_starts_24h',(SELECT coalesce(max(n),0) FROM accounts WHERE account IS NOT NULL),
 'backup_accounts',(SELECT count(*) FROM backups),
 'backup_verified_minutes',(SELECT greatest(0,floor(extract(epoch FROM statement_timestamp()-observed_at)/60))::bigint FROM reading),
 'backup_room_microusd',(SELECT account_room FROM reading))
$funding$;
ALTER FUNCTION public.collection_funding_concentration_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_funding_concentration_v1() FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_funding_concentration_v1() TO lab_arena_service;
DO $check$
BEGIN
 IF to_regrole('arena_queue_priority') IS NOT NULL THEN
   REVOKE ALL ON FUNCTION public.collection_funding_concentration_v1() FROM arena_queue_priority;
 END IF;
 IF NOT (SELECT had_create FROM pg_temp.funding_watch_schema_acl) THEN
   REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.funding_watch_schema_acl) THEN RAISE EXCEPTION 'schema ACL changed'; END IF;
END $check$;
NOTIFY pgrst,'reload schema';
COMMIT;
