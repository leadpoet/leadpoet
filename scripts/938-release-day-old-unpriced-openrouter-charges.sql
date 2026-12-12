-- Stop one unpriceable OpenRouter charge from freezing an evaluation roster for good. Its
-- reservation keeps counting against the miner, and nothing is settled or paid.
--
-- collection_evaluation_release_v1 holds both arms of a roster (reason unsettled_charge) while
-- any finished job has a funded call with no priced receipt, other than an OpenRouter 403 or 429
-- refusal (895). The billing sweep (scripts/reconcile_collection_generation.py) prices such a call
-- from the original account when OpenRouter keeps its generation. When the call dropped before a
-- generation ID came back, or OpenRouter answers 404 for the ID, 877 rightly keeps the reservation
-- until an exact charge is proved, but the roster then stays held forever. On 2026-12-12 this held
-- five arms of four rosters, among them both arms of the P-panel gap read remainder after 806 of
-- 1,520 slots: two Sonnet calls that dropped with no generation ID, and a Mini 502 and a Mini 200
-- without a cost whose generation lookups answered 404 for 20 hours.
--
-- An OpenRouter call still unpriced 24 hours after its job finished now stops holding release, the
-- same wait 877 gives a refusal. The receipt keeps its NULL cost, the reservation stays in the
-- miner's unresolved total and signed cap, and the sweep keeps looking the call up. A roster arm
-- with more than three such jobs holds again, so a systemic billing failure still stops the lane.
-- The job still counts as an unsettled_charge failure in the circuit breaker. Unpriced calls to
-- any other provider, and OpenRouter calls under a day old, hold exactly as before.
--
-- It also closes a gap 895 opened. A funded OpenRouter call with no receipt row at all (the worker
-- died after reserve_call and the lease expiry failed the job) read as neither unknown nor a
-- refusal, because its NULL status made the refusal test NULL. Such a call held before 895, and
-- now holds again, under the same one-day rule.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $aged$
DECLARE
 f constant regprocedure:='public.collection_evaluation_release_v1(text)'::regprocedure;
 edits constant text[]:=ARRAY[
  'unresolved boolean;',
  'unresolved boolean; aged_unknown integer;',

  $o$recent:='{}'; tripped:=false; failed_probe:=false; unresolved:=false;$o$,
  $n$recent:='{}'; tripped:=false; failed_probe:=false; unresolved:=false; aged_unknown:=0;$n$,

  'bills.unknown,bills.dispatched,bills.http_error',
  'bills.unknown,bills.holds,bills.dispatched,bills.http_error',

  $o$bool_or(r.cost_microusd IS NULL AND NOT (c.provider='openrouter' AND r.http_status IN (403,429))) AS unknown,$o$,
  $n$bool_or(r.cost_microusd IS NULL AND NOT coalesce(c.provider='openrouter' AND r.http_status IN (403,429),false)) AS unknown,
              -- 938: a funded call with no receipt is unpriced too. An OpenRouter charge still unpriced a day
              -- after its job finished stops holding release; more than three such jobs hold it again.
              bool_or(r.cost_microusd IS NULL AND NOT coalesce(c.provider='openrouter' AND r.http_status IN (403,429),false)
                      AND NOT coalesce(c.provider='openrouter' AND j.finished_at<statement_timestamp()-interval '24 hours',false)) AS holds,$n$,

  'unresolved:=unresolved OR coalesce(job.unknown,false);',
  $n$unresolved:=unresolved OR coalesce(job.holds,false);
     IF coalesce(job.unknown,false) AND NOT coalesce(job.holds,false) THEN aged_unknown:=aged_unknown+1; END IF;$n$,

  $o$IF unresolved THEN reason:='unsettled_charge';$o$,
  $n$IF unresolved OR aged_unknown>3 THEN reason:='unsettled_charge';$n$
 ];
 body text; attrs jsonb; i integer;
BEGIN
 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
 IF strpos(body,'-- 938:')>0 THEN
  FOR i IN 1..cardinality(edits)/2 LOOP
   IF cardinality(string_to_array(body,edits[2*i]))<>2 THEN
    RAISE EXCEPTION 'partial 938 release edit in %',f;
   END IF;
  END LOOP;
  RETURN;
 END IF;
 FOR i IN 1..cardinality(edits)/2 LOOP
  IF cardinality(string_to_array(body,edits[2*i-1]))<>2 THEN
   RAISE EXCEPTION 'unexpected release body in % at edit %',f,i;
  END IF;
  body:=replace(body,edits[2*i-1],edits[2*i]);
 END LOOP;
 EXECUTE body;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
  THEN RAISE EXCEPTION 'release function privileges changed in %',f; END IF;
END
$aged$;

COMMIT;
