-- Sales 1000 #227. Serialize the 67 selected untouched Nano jobs after both signed probes pass review.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $migration$
DECLARE
 f constant regprocedure := 'public.collection_evaluation_release_v1(text)'::regprocedure;
 prior constant text := $old$   -- #227 isolated collection. Keep all original bills, signatures and holds.
   IF p_batch IN ('pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42',
                  'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6')
      AND model='mistralai/mistral-5-nano' THEN
     DECLARE
       probe integer := CASE WHEN p_batch='pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42' THEN 146 ELSE 133 END;
       first_failure integer := CASE WHEN probe=146 THEN 140 ELSE 123 END;
       historical_digest text := CASE WHEN probe=146
         THEN '9018192330279fd523199c177d560e818df092a16ba862c87ad98c6838100182'
         ELSE 'c4603d43371fdc7c7aeb4a1cb86068dbf340d422651e39393dfbefc99e9b3e58' END;
       observed text;
       positions integer[];
     BEGIN
       eligible_slots:='{}';
       IF reason IN ('unsettled_charge','one_probe')
          AND pending=0 AND NOT failed_probe AND tripped AND NOT ranked_canary_pending
          AND probe_after<=statement_timestamp() AND open_slots[1]=probe
          AND measured=first_failure AND interrupted=probe-first_failure
          AND NOT EXISTS (SELECT FROM public.collection_jobs j
                          WHERE j.batch_id=p_batch AND (j.slot>=probe OR j.attempt<>1)) THEN
         -- Every failed or unpriced funded call must be in the signed census.
         SELECT array_agg(j.slot::integer ORDER BY j.slot),
                encode(sha256(convert_to(string_agg(
                  CASE WHEN r.http_status=404 AND c.provider='openrouter'
                   AND d.receipt#>>'{document,standing_job}'=j.job_id::text
                   AND d.receipt#>>'{document,standing_request}'=c.request_id
                   AND d.receipt#>>'{document,request_sha256}'=c.request_hash
                   AND d.receipt#>>'{document,response_sha256}'=r.response_hash
                   AND d.receipt#>>'{document,generation_id}'=r.provider_id
                  THEN encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') ELSE 'invalid' END,
                  '' ORDER BY j.slot),'UTF8')),'hex')
           INTO positions,observed
           FROM public.collection_jobs j
           JOIN public.collection_calls c USING(job_id)
           LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
           LEFT JOIN public.collection_vault_dispatches d USING(job_id,request_id)
          WHERE j.batch_id=p_batch AND c.key_id IS NOT NULL
            AND (j.status='failed' OR r.cost_microusd IS NULL);
         IF positions=ARRAY(SELECT generate_series(first_failure,probe-1))
            AND observed=historical_digest THEN
           reason:='one_probe';
           eligible_slots:=ARRAY[probe::bigint];
         END IF;
       END IF;
       IF cardinality(eligible_slots)=0 AND reason IN ('one_probe','wave_open') THEN
         reason:='probe_review_required';
       END IF;
     END;
   END IF;
   RETURN NEXT;
 END LOOP;
END$old$;
 replacement constant text := $new$   -- #227 isolated collection. Keep all original bills, signatures and holds.
   IF p_batch IN ('pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42',
                  'pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6')
      AND model='mistralai/mistral-5-nano' THEN
     DECLARE
       probe integer := CASE WHEN p_batch='pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42' THEN 146 ELSE 133 END;
       first_failure integer := CASE WHEN probe=146 THEN 140 ELSE 123 END;
       historical_digest text := CASE WHEN probe=146
         THEN '9018192330279fd523199c177d560e818df092a16ba862c87ad98c6838100182'
         ELSE 'c4603d43371fdc7c7aeb4a1cb86068dbf340d422651e39393dfbefc99e9b3e58' END;
       observed text;
       positions integer[];
     BEGIN
       eligible_slots:='{}';
       IF reason IN ('unsettled_charge','wave_open')
          AND pending=0 AND NOT failed_probe AND NOT tripped AND NOT ranked_canary_pending
          AND probe_after IS NULL AND open_slots[1]>probe
          AND measured>=first_failure+1 AND interrupted=probe-first_failure
          AND NOT EXISTS (SELECT FROM public.collection_jobs j
                          WHERE j.batch_id=p_batch AND j.attempt<>1) THEN
         -- Every failed or unpriced funded call must be in the signed census.
         SELECT array_agg(j.slot::integer ORDER BY j.slot),
                encode(sha256(convert_to(string_agg(
                  CASE WHEN r.http_status=404 AND c.provider='openrouter'
                   AND d.receipt#>>'{document,standing_job}'=j.job_id::text
                   AND d.receipt#>>'{document,standing_request}'=c.request_id
                   AND d.receipt#>>'{document,request_sha256}'=c.request_hash
                   AND d.receipt#>>'{document,response_sha256}'=r.response_hash
                   AND d.receipt#>>'{document,generation_id}'=r.provider_id
                  THEN encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') ELSE 'invalid' END,
                  '' ORDER BY j.slot),'UTF8')),'hex')
           INTO positions,observed
           FROM public.collection_jobs j
           JOIN public.collection_calls c USING(job_id)
           LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
           LEFT JOIN public.collection_vault_dispatches d USING(job_id,request_id)
          WHERE j.batch_id=p_batch AND c.key_id IS NOT NULL
            AND (j.status='failed' OR r.cost_microusd IS NULL);
         IF positions=ARRAY(SELECT generate_series(first_failure,probe-1))
            AND observed=historical_digest THEN
           reason:='wave_open';
           eligible_slots:=open_slots[1:1];
         END IF;
       END IF;
       IF cardinality(eligible_slots)=0 AND reason IN ('one_probe','wave_open') THEN
         reason:='probe_review_required';
       END IF;
     END;
   END IF;
   RETURN NEXT;
 END LOOP;
END$new$;
 original text;
 definition text;
 attrs jsonb;
 expected constant text := '27dde43fa658b61681bd1f36f18227d452f8ad47f8e39bdef8459eadbdbac2f0';
 verified boolean;
BEGIN
 SELECT prosrc,pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc'
   INTO STRICT original,definition,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole
   AND NOT p.prosecdef AND p.provolatile='s';
 IF encode(sha256(convert_to(original,'UTF8')),'hex')=expected THEN RETURN; END IF;
 IF encode(sha256(convert_to(original,'UTF8')),'hex')<>'f392f4467b7f3bf1b4207c8d322eb88ca03519db73dcff35544cc5a9eb058a96'
    OR cardinality(string_to_array(definition,prior))<>2
 THEN RAISE EXCEPTION 'unexpected Sales release predecessor'; END IF;
 EXECUTE replace(definition,prior,replacement);
 IF NOT EXISTS (SELECT FROM pg_proc p WHERE p.oid=f AND to_jsonb(p)-'prosrc'=attrs
                AND encode(sha256(convert_to(prosrc,'UTF8')),'hex')=expected)
 THEN RAISE EXCEPTION 'Sales release body or authority drift'; END IF;

 SELECT count(*)=2 AND bool_and(r.reason='wave_open' AND r.eligible_slots=ARRAY[v.probe::bigint+1]
    AND EXISTS (SELECT FROM public.collection_jobs j
                 WHERE j.batch_id=v.bid AND j.slot=v.probe AND j.attempt=1
                   AND j.finished_at IS NOT NULL AND j.artifact_sha256 IS NOT NULL
                   AND j.status='accepted' AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL)
    AND (SELECT array_agg(s.slot::integer ORDER BY s.slot)
         FROM public.collection_selected_slots s WHERE s.batch_id=v.bid
         AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE j.batch_id=s.batch_id AND j.slot=s.slot))
        =ARRAY(SELECT generate_series(v.probe+1,v.last_slot)))
 INTO verified
 FROM (VALUES
   ('pool-a6b5a13b524c621f928f07d7f2da65e635a07a128d482f87e271cd6b981a8c42',146,190),
   ('pool-c1d493d7592b9cae28a330e2730f58ad798099256434effa3e401815815759b6',133,156)
 ) AS v(bid,probe,last_slot)
 CROSS JOIN LATERAL public.collection_evaluation_release_v1(v.bid) r
 WHERE r.model='mistralai/mistral-5-nano';
 IF verified IS NOT TRUE THEN RAISE EXCEPTION 'Sales probe inventory or eligibility differs'; END IF;
END
$migration$;
COMMIT;
