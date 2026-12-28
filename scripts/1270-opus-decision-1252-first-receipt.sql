-- 1252 / 1030, registration 1269. Select the original opening pair once.
-- Limit that batch to the first draw until a separate reviewed migration
-- binds its signed Google endpoint evidence and independently reconciled bill.
-- No elapsed time, job status, payment or eligibility flag lifts this hold.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
 bid constant text:='pool-0b62f29ac5bbbd32e514cec6d1f20b0433a73e140898891f9d4207a8f29d450a';
 opening constant text:='a05298f57e7d08255acd737c07d0d75f1e71d0f190057cf27ec671bc4b040157';
 pilot constant text:='Opus Decision 1252 (opus-decision-2026-12-28) wave 1 depth 1 claude-opus-5.6 part ';
 gate constant regprocedure:='public.collection_evaluation_release_v1(text)'::regprocedure;
 guard constant regprocedure:='public.collection_evaluation_job_guard_v1()'::regprocedure;
 claim constant regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 prior_acl aclitem[]; had_create boolean; item record; body text; attrs jsonb; revised text;
BEGIN
 IF NOT EXISTS (
     SELECT FROM public.collection_evaluation_rosters e JOIN public.collection_batches b USING(batch_id)
     WHERE b.batch_id=bid AND b.mode='live' AND b.harness_commit='97a3cd9813dc7eede867fd2a5c68a21872d9ca3d'
       AND e.namespace='evaluation' AND e.purpose='evaluation_chat_v1' AND e.canary_slots=ARRAY[0,1]
       AND e.route_map='{"anthropic/claude-opus-5.6":"google-vertex/global"}'::jsonb
       AND e.slot_caps='{"anthropic/claude-opus-5.6":192185}'::jsonb AND b.budgets=e.slot_caps
       AND jsonb_array_length(b.scenario_ids)=3168 AND jsonb_array_length(b.models)=3168
       AND NOT EXISTS (SELECT FROM generate_series(0,3167) n WHERE
           (b.scenario_ids->>n,b.models->>n) IS DISTINCT FROM
           ('OpusOriginalDecisionw1d1-s'||(n+1)::text,'anthropic/claude-opus-5.6'::text)))
    OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
         AND purpose=pilot||'1' AND enabled AND slot_count=2 AND max_spend_microusd=384370)
    OR (SELECT count(*)=160 AND count(*) FILTER(WHERE enabled)=1 AND sum(slot_count)=3168
            AND sum(max_spend_microusd)=608842080 FROM arena_ops.approved_scopes
            WHERE starts_with(purpose,pilot)) IS NOT TRUE
 THEN RAISE EXCEPTION '1252 opening or registered roster differs'; END IF;
 IF EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=bid)
    OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=bid)
    OR EXISTS (SELECT FROM public.collection_standing_route_slots WHERE source_batch=bid OR successor_batch=bid)
    OR EXISTS (SELECT FROM arena_ops.priority_audit JOIN arena_ops.approved_scopes USING(scope_sha256)
               WHERE starts_with(purpose,pilot))
 THEN RAISE EXCEPTION '1252 has prior activity, reconcile without selecting again'; END IF;
 IF NOT EXISTS (SELECT FROM pg_proc WHERE oid=claim AND proowner='lab_arena_owner'::regrole
       AND strpos(prosrc,bid)>0 AND strpos(prosrc,'public.collection_evaluation_release_v1(p_batch)')>0
       AND strpos(prosrc,'(n=ANY(release_slots)) IS NOT TRUE')>0)
    OR NOT EXISTS (SELECT FROM pg_trigger WHERE tgrelid='public.collection_jobs'::regclass
       AND tgname='collection_evaluation_job_guard' AND tgtype=7 AND tgqual IS NULL
       AND tgnargs=0 AND tgenabled IN ('O','A') AND tgfoid=guard)
 THEN RAISE EXCEPTION '1252 claim or insert guard is unavailable'; END IF;

 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE')
 INTO STRICT prior_acl,had_create FROM pg_namespace WHERE nspname='public';
 IF NOT had_create THEN GRANT CREATE ON SCHEMA public TO lab_arena_owner; END IF;
 -- Intersect the normal release, including its existing stop reasons, with
 -- slot zero. Also reject any out-of-band job insert for a later slot.
 FOR item IN SELECT * FROM (VALUES
  (gate,'   RETURN NEXT;',format($eligible$   IF p_batch=%L AND cardinality(eligible_slots)>0 THEN
     eligible_slots:=ARRAY(SELECT s FROM unnest(eligible_slots) s WHERE s=0);
     IF cardinality(eligible_slots)=0 THEN reason:='probe_review_required'; END IF;
   END IF;
$eligible$,bid)),
  (guard,' IF NEW.slot <> ALL(e.canary_slots)',format($insert$ IF NEW.batch_id=%L AND NEW.slot IS DISTINCT FROM 0 THEN
   RAISE EXCEPTION '1252 first signed receipt requires review';
 END IF;
$insert$,bid))
 ) AS edits(fn,marker,patch) LOOP
   SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
   FROM pg_proc p WHERE p.oid=item.fn AND p.proowner='lab_arena_owner'::regrole
     AND strpos(p.prosrc,bid)>0;
   IF cardinality(string_to_array(body,item.marker))<>2 THEN
     RAISE EXCEPTION '1252 unknown predecessor in %',item.fn;
   END IF;
   revised:=item.patch||item.marker;
   IF strpos(body,revised)=0 THEN
     body:=replace(body,item.marker,revised);
     EXECUTE body;
   END IF;
   IF cardinality(string_to_array(body,item.patch))<>2 OR pg_get_functiondef(item.fn) IS DISTINCT FROM body
      OR (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=item.fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION '1252 hold or authority differs in %',item.fn; END IF;
 END LOOP;
 IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl
 THEN RAISE EXCEPTION '1252 public schema authority changed'; END IF;
END $migration$;
COMMIT;
