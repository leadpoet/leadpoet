-- Keep the original provider spend and full unknown-call reservations in the
-- capacity denominator. Credit only the shares that the native reward quote owes.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $patch$
DECLARE
 f regprocedure:='public.collection_worker_cohorts_v1(integer,timestamptz)'::regprocedure;
 original text; attrs jsonb; updated text; marker text; replacement text;
 target text := $target$CASE
            WHEN p_tier<66 THEN j.price_microusd
            WHEN j.status<>'accepted' OR j.accepted_epoch IS NULL OR j.network<>'finney' OR j.netuid<>71 THEN 0
            WHEN NOT EXISTS (SELECT FROM public.collection_forfeited_jobs x WHERE x.job_id=j.job_id)
              AND NOT EXISTS (SELECT FROM open_findings) THEN j.price_microusd
            ELSE (SELECT coalesce(sum(share.price_microusd),0)::bigint
              FROM public.collection_job_payees_v1(j) share
              WHERE NOT EXISTS (SELECT FROM public.collection_forfeited_jobs x
                      WHERE (x.job_id,x.miner_hotkey)=(j.job_id,share.miner_hotkey))
                AND (NOT EXISTS (SELECT FROM open_findings b WHERE b.miner_hotkey=share.miner_hotkey)
                  OR EXISTS (SELECT FROM public.lab_arena_accepted_weight_states s
                      WHERE s.network=j.network AND s.netuid=j.netuid AND s.epoch=j.accepted_epoch+1)))
          END AS quotable_target$target$;
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT original,attrs FROM pg_proc p
 WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole AND NOT p.prosecdef AND p.provolatile='s';
 IF EXISTS(SELECT FROM pg_proc p WHERE p.oid=f
    AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b45e29b7a5dbffac6ac3894b9824aa9c9152bc53a269ed2f1fa345aca03fbda5')
 THEN RETURN; END IF;
 IF NOT EXISTS(SELECT FROM pg_proc p WHERE p.oid=f
    AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='03072750f0c85ad2a895073233319aa51ea14c9ae4385b63c2add3825be74ec4')
 THEN RAISE EXCEPTION 'unexpected worker economics policy'; END IF;
 updated:=original;
 FOR marker,replacement IN VALUES
   ('WITH jobs AS MATERIALIZED (',
    'WITH open_findings AS MATERIALIZED (SELECT DISTINCT miner_hotkey FROM public.collection_open_logging_findings_v1()), jobs AS MATERIALIZED ('),
   ('g.concurrent_claims,g.model,g.route',target||',g.concurrent_claims,g.model,g.route'),
   ('SELECT j.status,j.price_microusd,b.exposure','SELECT j.status,j.quotable_target,b.exposure'),
   ('ELSE count(*) FILTER(WHERE j.status=''accepted'')*2>p_tier',
    'ELSE count(*) FILTER(WHERE j.status=''accepted'' AND j.quotable_target>0)*2>p_tier'),
   ('bool_or(j.status=''accepted'' AND NOT EXISTS (',
    'bool_or(j.status=''accepted'' AND (p_tier<66 OR j.quotable_target>0) AND NOT EXISTS ('),
   ('count(*) FILTER(WHERE status=''accepted'')>=p_tier',
    'count(*) FILTER(WHERE status=''accepted'' AND quotable_target>0)>=p_tier'),
   ('sum(price_microusd)>=sum(exposure)','sum(quotable_target)>=sum(exposure)')
 LOOP
   IF cardinality(string_to_array(updated,marker))<>2 THEN RAISE EXCEPTION 'unexpected worker capacity input'; END IF;
   updated:=replace(updated,marker,replacement);
 END LOOP;
 EXECUTE updated;
 IF NOT EXISTS(SELECT FROM pg_proc p WHERE p.oid=f AND to_jsonb(p)-'prosrc'=attrs
    AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='b45e29b7a5dbffac6ac3894b9824aa9c9152bc53a269ed2f1fa345aca03fbda5')
 THEN RAISE EXCEPTION 'worker cohort policy or authority changed'; END IF;
END
$patch$;
COMMIT;
