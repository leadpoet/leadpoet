-- Read a fresh wallet from recent active charges and exact outstanding originals.
-- Payer membership, live reservations, price precedence and historical reads
-- retain their original policies. An incomplete index falls back to that ledger.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='45s';
CREATE INDEX IF NOT EXISTS collection_wallet_completed_time ON public.collection_jobs(finished_at,openrouter_key_id)
 WHERE finished_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS collection_wallet_other_history ON public.collection_jobs(openrouter_key_id,job_id)
 WHERE mode<>'live' OR batch_id NOT LIKE 'pool-%';
CREATE INDEX IF NOT EXISTS collection_wallet_running_key ON public.collection_jobs(openrouter_key_id,job_id)
 WHERE status='running';

DO $migration$
DECLARE
 fn regprocedure := 'public.collection_credit_debits_v1(uuid[],timestamptz)'::regprocedure;
 original text; definition text; attrs jsonb; old_fresh text; replacement text;
 fresh_marker text := 'THEN (';
 tail_marker text := ') ELSE (';
BEGIN
 SELECT p.prosrc,pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT original,definition,attrs
 FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='s'
   AND p.prolang=(SELECT oid FROM pg_language WHERE lanname='sql');
 IF strpos(original,'/* original_pending_wallet_v1 */')>0 THEN RETURN; END IF;
 IF encode(sha256(convert_to(original,'UTF8')),'hex')<>'c22e0c9ef3b706f3f9f8d5e189db3e6a52002cc8ae14c298ae496fdae25e771c'
   OR to_regclass('public.collection_key_cost_totals') IS NULL
 THEN RAISE EXCEPTION 'unexpected native provider debit source'; END IF;
 old_fresh:=substr(original,strpos(original,fresh_marker)+length(fresh_marker),
                   strpos(original,E'\n'||tail_marker)-strpos(original,fresh_marker)-length(fresh_marker));
 -- Both sources must agree on the wallet's total outstanding provider holds.
 -- The fallback also handles a missing key total, an unexpected key provider
 -- or a disabled ledger hook. Unknown invoices are never interpreted as paid.
 replacement:=$wallet$COALESCE((/* original_pending_wallet_v1 */
WITH wallet AS MATERIALIZED (
 SELECT DISTINCT h.key_id,h.provider FROM public.collection_keys e JOIN public.collection_keys h
 ON (h.provider,h.fingerprint)=(e.provider,e.fingerprint) WHERE e.key_id=ANY(p_keys)
), summary AS (
 SELECT count(*)=count(t.unresolved_microusd) AND coalesce(bool_and(w.provider='openrouter'),true) AS valid,
        coalesce(sum(t.unresolved_microusd),0) AS total
 FROM wallet w LEFT JOIN public.collection_key_cost_totals t USING(key_id)
), original_pending AS MATERIALIZED (
 SELECT j.job_id,j.status,j.finished_at,true AS standing,c.reserved_microusd
 FROM public.collection_unsettled_standing_calls u JOIN public.collection_calls c USING(job_id,request_id)
 JOIN wallet w ON w.key_id=c.key_id JOIN public.collection_jobs j ON j.job_id=c.job_id AND j.openrouter_key_id=w.key_id
 LEFT JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(u.job_id,u.request_id)
 WHERE j.mode='live' AND j.batch_id LIKE 'pool-%' AND r.cost_microusd IS NULL
 UNION ALL SELECT j.job_id,j.status,j.finished_at,j.batch_id LIKE 'pool-%',c.reserved_microusd
 FROM public.collection_jobs j JOIN wallet w ON w.key_id=j.openrouter_key_id
 JOIN public.collection_calls c ON c.job_id=j.job_id AND c.key_id=w.key_id
 LEFT JOIN public.collection_call_receipts r ON (r.job_id,r.request_id)=(c.job_id,c.request_id)
 WHERE (j.mode<>'live' OR j.batch_id NOT LIKE 'pool-%') AND r.cost_microusd IS NULL
), recent AS MATERIALIZED (
 SELECT j.job_id FROM public.collection_jobs j WHERE j.finished_at>=at_time AND j.openrouter_key_id IN (SELECT key_id FROM wallet)
 UNION SELECT j.job_id FROM public.collection_jobs j WHERE j.status='running' AND j.openrouter_key_id IN (SELECT key_id FROM wallet)
)
SELECT CASE WHEN summary.valid
 AND current_setting('session_replication_role')<>'replica'
 AND (SELECT count(*) FROM pg_trigger t WHERE t.tgenabled IN ('A','O') AND
       (t.tgrelid,t.tgname,t.tgfoid) IN (
       ('public.collection_calls'::regclass,'collection_index_reserved_bill','public.collection_index_pending_bill_v1()'::regprocedure),
       ('public.collection_call_receipts'::regclass,'collection_index_known_bill','public.collection_index_pending_bill_v1()'::regprocedure),
       ('public.collection_calls'::regclass,'collection_add_original_reservation','public.collection_track_original_key_cost_v1()'::regprocedure),
       ('public.collection_call_receipts'::regclass,'collection_price_original_reservation','public.collection_track_original_key_cost_v1()'::regprocedure),
       ('public.collection_keys'::regclass,'collection_start_key_costs','public.collection_track_original_key_cost_v1()'::regprocedure)))=5
 AND (SELECT coalesce(sum(reserved_microusd),0) FROM original_pending)=summary.total THEN (
 SELECT coalesce(sum(greatest(bills.used,CASE WHEN j.status='running' AND k.revoked_at IS NULL AND j.lease_expires_at>statement_timestamp()
                                              THEN j.budget_microusd ELSE 0 END)),0)::bigint
 FROM recent x JOIN public.collection_jobs j USING(job_id) JOIN public.collection_keys k ON k.key_id=j.openrouter_key_id
 CROSS JOIN LATERAL (SELECT coalesce(sum(coalesce(r.cost_microusd,c.reserved_microusd)),0) AS used
       FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
       WHERE c.job_id=j.job_id AND c.key_id=j.openrouter_key_id) bills
) + (SELECT coalesce(sum(reserved_microusd),0)::bigint FROM original_pending WHERE status<>'running'
      AND (status<>'accepted' OR NOT standing) AND (finished_at<at_time OR finished_at IS NULL))
END FROM summary
),($wallet$||old_fresh||'))';
 IF cardinality(string_to_array(original,old_fresh))<>2 THEN RAISE EXCEPTION 'unexpected fresh window'; END IF;
 EXECUTE replace(definition,original,replace(original,old_fresh,replacement));
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
 THEN RAISE EXCEPTION 'provider debit privileges changed'; END IF;
END
$migration$;
COMMIT;
