-- Owner decision, December 27 2026: one funding account pays until it cannot, then the next one starts.
-- Before this, each start went to the account with the most free money, so two normal (priority 1)
-- accounts took turns once their balances met. Priority still comes first: reserves (priority 0) wait
-- until no normal key qualifies. A new payer is still the one with the most free money.
--
-- The paying account is the one behind the latest start at that priority. It keeps its place while its
-- balance reading is old, so a pause in work does not hand the queue to a smaller account.
-- Eligibility, budgets, prices, reward rates and locks do not change. Research grants keep their order.
-- Undo: 1264-drain-one-payer-first-rollback.sql.template restores the exact previous text.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $patch$
DECLARE
 f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 original text; patched text; attributes jsonb; prior_acl aclitem[]; had_create boolean;
 rooms constant text:=$old$WITH standing_provider_rooms AS MATERIALIZED (SELECT * FROM public.collection_provider_rooms_v1()),$old$;
 payer constant text:=$new$
    -- 1264: the account behind a priority's latest start keeps paying until none of its keys qualifies.
    standing_current_payer AS MATERIALIZED (
     SELECT DISTINCT ON (recent.payer_priority) recent.payer_priority,recent.payer_account,
       EXISTS(SELECT FROM standing_provider_rooms seen JOIN public.collection_provider_credit seen_credit ON seen_credit.key_id=seen.key_id
              WHERE seen_credit.account=recent.payer_account) AS payer_observed
     FROM (SELECT DISTINCT funder.miner_hotkey FROM public.collection_registrations funder
           WHERE funder.mode='live' AND funder.consent#>>'{body,task_scope}'='sales_sandbox') funders
     CROSS JOIN LATERAL (
       SELECT (paid_grant.consent#>>'{body,priority}')::integer AS payer_priority,paid_credit.account AS payer_account,last_start.created_at AS started
       FROM (SELECT started_job.registration_id,started_job.openrouter_key_id,started_job.created_at
             FROM public.collection_jobs started_job
             WHERE started_job.miner_hotkey=funders.miner_hotkey AND started_job.mode='live'
             ORDER BY started_job.created_at DESC LIMIT 1) last_start
       JOIN public.collection_registrations paid_grant ON paid_grant.registration_id=last_start.registration_id
       JOIN public.collection_provider_credit paid_credit ON paid_credit.key_id=last_start.openrouter_key_id
       WHERE paid_grant.consent#>>'{body,task_scope}'='sales_sandbox') recent
     ORDER BY recent.payer_priority,recent.started DESC),$new$;
 normal_only constant text:=$old$WHERE (r.consent#>>'{body,priority}')::integer=1
    AND o.key_id=ANY(ARRAY(SELECT cr.key_id FROM standing_provider_rooms cr WHERE cr.provider_room>=spending))$old$;
 -- With no fresh reading of the paying account, the second query ranks every key, observed or not.
 keeps_place constant text:=$new$
     AND NOT EXISTS(SELECT FROM standing_current_payer unread WHERE unread.payer_priority=1 AND NOT unread.payer_observed)$new$;
 by_priority constant text:=$old$ORDER BY (r.consent#>>'{body,priority}')::int DESC,$old$;
 by_room constant text:=$old$CASE WHEN balance.provider_room IS NULL THEN 0 ELSE least(capacity.available,balance.provider_room) END DESC,r.created_at,r.registration_id$old$;
 by_payer constant text:=$new$EXISTS(SELECT FROM standing_current_payer paying JOIN public.collection_provider_credit paying_credit ON paying_credit.account=paying.payer_account
      WHERE paying.payer_priority=(r.consent#>>'{body,priority}')::integer AND paying_credit.key_id=o.key_id) DESC,$new$;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT original,attributes
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='v';
 IF strpos(original,payer)>0 AND strpos(original,keeps_place)>0
    AND cardinality(string_to_array(original,by_priority||by_payer||by_room))=3 THEN RETURN; END IF;
 IF strpos(original,'standing_current_payer')>0 THEN RAISE EXCEPTION 'partly installed payer order'; END IF;
 IF cardinality(string_to_array(original,rooms))<>2 OR cardinality(string_to_array(original,normal_only))<>2
    OR cardinality(string_to_array(original,by_priority||by_room))<>3
 THEN RAISE EXCEPTION 'unrecognized standing payer order'; END IF;
 -- The latest start of each hotkey is one index probe. Without the index every claim would scan the jobs.
 IF NOT EXISTS(SELECT FROM pg_index i WHERE i.indexrelid=to_regclass('public.collection_owner_recent') AND i.indisvalid)
 THEN RAISE EXCEPTION 'payer order needs collection_owner_recent'; END IF;
 patched:=replace(replace(replace(original,rooms,rooms||payer),normal_only,normal_only||keeps_place),
   by_priority||by_room,by_priority||by_payer||by_room);
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO prior_acl,had_create FROM pg_namespace WHERE nspname='public';
 GRANT CREATE ON SCHEMA public TO lab_arena_owner;
 EXECUTE patched;
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attributes
    OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
 THEN RAISE EXCEPTION 'standing payer authority changed'; END IF;
END
$patch$;
COMMIT;
