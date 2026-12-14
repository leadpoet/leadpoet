-- A receipt may settle long after a job finishes. A busy signer or full
-- epoch must not strand that credit. Keep 907's cutover and batch limit.
BEGIN;
SET LOCAL lock_timeout='2s';
SET LOCAL statement_timeout='15s';
SET LOCAL search_path=pg_catalog;

DO $retry$
DECLARE
 f constant regprocedure := 'public.collection_credit_settled_usage_sweep_v1(integer)'::regprocedure;
 candidate constant text := $query$SELECT j.job_id FROM public.collection_jobs j
  JOIN public.collection_governed_jobs g ON g.job_id=j.job_id AND g.finished_epoch IS NOT NULL
  WHERE j.mode='live' AND j.status IN ('failed','rejected') AND j.batch_id ~ '^pool-[0-9a-f]{64}$'
    AND j.finished_at>=(SELECT x.cutover_at FROM public.collection_settled_usage_cutover x)
    AND NOT EXISTS(SELECT FROM public.collection_interrupted_reimbursements i WHERE i.job_id=j.job_id)
    AND EXISTS(
      -- Exclude credited calls before reading and validating receipt history.
      WITH uncredited AS MATERIALIZED (
        SELECT c.job_id,c.request_id,c.provider,c.reserved_microusd
        FROM public.collection_calls c
        WHERE c.job_id=j.job_id AND c.key_id IN (j.openrouter_key_id,j.deepline_key_id)
          AND NOT EXISTS(SELECT FROM public.collection_settled_usage_credits s
                         WHERE (s.job_id,s.request_id)=(c.job_id,c.request_id))
      )
      SELECT FROM uncredited c JOIN public.collection_call_receipts r USING(job_id,request_id)
      WHERE r.cost_microusd>0 AND r.cost_microusd<=c.reserved_microusd
        AND r.provider_id ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{0,199}$'
        AND NOT EXISTS(SELECT FROM public.collection_call_receipts other
                       WHERE other.provider_id=r.provider_id
                         AND (other.job_id,other.request_id)<>(r.job_id,r.request_id))
        AND (c.provider<>'deepline' OR EXISTS(SELECT FROM public.collection_vault_dispatches d
                       WHERE (d.job_id,d.request_id)=(c.job_id,c.request_id))))
  ORDER BY j.finished_at DESC LIMIT p_limit$query$;
 old_source text;
 definition text;
 attrs jsonb;
 args text;
BEGIN
 -- As in 907, compare declared defaults, not parser offsets in proargdefaults.
 SELECT p.prosrc,pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc'-'proargdefaults',pg_get_function_arguments(p.oid)
 INTO STRICT old_source,definition,attrs,args FROM pg_proc p
 WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='v';
 IF strpos(old_source,candidate)>0 THEN RETURN; END IF;
 -- Change only the candidate query of the original 907 sweep. The function
 -- that verifies a bill, checks capacity and writes the credit is unchanged.
 IF encode(sha256(convert_to(old_source,'UTF8')),'hex') <> 'bfa63d19544b1eadd9aae6724a72624b100690bcd432cab81feb80f31fee6593' THEN
  RAISE EXCEPTION 'unexpected settled usage sweep';
 END IF;
 EXECUTE replace(definition,substring(old_source FROM 'SELECT j[.]job_id.*LIMIT p_limit'),candidate);
 IF (SELECT to_jsonb(p)-'prosrc'-'proargdefaults' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
    OR pg_get_function_arguments(f) IS DISTINCT FROM args
    OR strpos((SELECT prosrc FROM pg_proc WHERE oid=f),candidate)=0 THEN
  RAISE EXCEPTION 'settled usage sweep replacement failed';
 END IF;
END
$retry$;
COMMIT;
