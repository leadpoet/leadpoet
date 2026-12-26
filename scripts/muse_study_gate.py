"""Render the two release gates of a registered Muse study: the whole pilot, then all of main.

python -m scripts.muse_study_gate REGISTRATION.sql --pilot-blocks 16 --stage pilot
python -m scripts.muse_study_gate REGISTRATION.sql --pilot-blocks 16 --stage main \
    --export SHA256 --receipts SHA256 --provider MICROUSD --target MICROUSD

Input is the merged disabled registration, so each scope, batch and cap was already reviewed.
The live claim path holds slots 2..19 of every block until its first two calls are accepted and
billed (865, 888, 889). These gates add the order between stages, exact activity counts, signed
evidence and bills. The three main-stage figures come from an independently verified export.
Prints SQL only. It still needs review, CI and the normal migration. It selects nothing.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from scripts.muse_study_registration import CAP, MODEL, ROUTE, STUDIES, TERMS, require

PRIORITY = "b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936"
HEX = re.compile("[0-9a-f]{64}")


def _pin(items, joiner=","):
    return sha256(joiner.join(items).encode()).hexdigest()


def load(registration):
    """Read back the exact inventory that the disabled migration installed."""
    raw = registration.encode()
    parts = raw.split(b"$pins$")
    require(len(parts) == 3, "expected one registered inventory")
    plan = json.loads(parts[1])
    stem, rows = plan["stem"], plan["batches"]
    require(STUDIES.get(stem) == plan["card"] and plan["status"] == "review_only"
            and re.fullmatch("[0-9a-f]{40}", plan["source"]), "unknown study")
    require(sha256(parts[1]).hexdigest().encode() in parts[2], "registration digest is missing")
    for i, row in enumerate(rows):
        require(row["prefix"] == f"{stem}{i:03d}" and row["slots"] == 20 and row["repeat"] == 1
                and row["model"] == MODEL and row["route"] == ROUTE, "every block needs 20 Muse slots")
        for part, start, stop in (("canary", 0, 2), ("held", 2, 20)):
            window = row[part]
            require((window["start"], window["stop"], window["slot_count"], window["max_spend_microusd"])
                    == (start, stop, stop - start, (stop - start) * CAP) and HEX.fullmatch(window["scope_sha256"]),
                    "unexpected window")
    return plan, sha256(raw).hexdigest(), sha256(parts[1]).hexdigest()


def render(registration, *, pilot_blocks, stage, evidence=None):
    plan, registered, review = load(registration)
    stem, rows, blocks = plan["stem"], plan["batches"], len(plan["batches"])
    require(type(pilot_blocks) is int and 0 < pilot_blocks < blocks <= 1000 and stage in ("pilot", "main"),
            "invalid stage or pilot size")
    scopes = [r[p]["scope_sha256"] for r in rows for p in ("canary", "held")]
    batches = [r["batch"] for r in rows]
    require(len(set(scopes)) == 2 * blocks and len(set(batches)) == blocks, "repeated scope or batch")
    pilot, main, jobs = scopes[:2 * pilot_blocks], scopes[2 * pilot_blocks:], 20 * pilot_blocks
    values = dict(stem=stem, card=plan["card"], source=plan["source"], roster=plan["roster"], review=review,
                  registered=registered, model=MODEL, route=ROUTE, cap=CAP, terms=TERMS, priority=PRIORITY,
                  blocks=blocks, windows=2 * blocks, scope_pin=_pin(scopes), batch_pin=_pin(batches),
                  pilot_pin=_pin(pilot), main_pin=_pin(main), pilot_blocks=pilot_blocks, pilot_windows=len(pilot),
                  main_windows=len(main), jobs=jobs, main_jobs=20 * (blocks - pilot_blocks))
    if stage == "pilot":
        require(evidence is None, "the pilot has no earlier evidence")
        values.update(title=f"Enable only the {jobs} excluded pilot positions, {len(pilot)} windows.",
                      checks=_FIRST, chosen="scopes[1:%d]" % len(pilot), before=0, after=len(pilot), slots=jobs,
                      evidence_lines="-- No main position, selection, lease or payment.\n", declare="")
    else:
        require(evidence and set(evidence) == {"export", "receipts", "provider", "target"}
                and all(isinstance(evidence[k], str) and HEX.fullmatch(evidence[k]) for k in ("export", "receipts"))
                and all(type(evidence[k]) is int and evidence[k] > 0 for k in ("provider", "target"))
                and evidence["provider"] < evidence["target"] <= jobs * CAP * 13 // 10, "verified pilot evidence required")
        values.update(title=f"Enable the {20 * (blocks - pilot_blocks)} main positions after {jobs} verified pilot originals.",
                      checks=_AFTER, chosen="scopes[%d:]" % (len(pilot) + 1), before=len(pilot), after=2 * blocks,
                      slots=20 * (blocks - pilot_blocks), declare=_DECLARE, **evidence,
                      evidence_lines=f"-- Signed native export {evidence['export']}\n"
                                     "-- No selection, retry, unapproved scope or payment.\n")
    def fill(text):
        return re.sub(r"@(\w+)@", lambda m: str(values[m[1]]), text)
    sql = fill(fill(_BODY))
    require("@" not in sql, "unfilled value")
    return sql


_DECLARE = """  verified_receipts constant text := '@receipts@';
  verified_provider constant bigint := @provider@;
  verified_target constant bigint := @target@;
  pilot text[];
  signed_jobs bigint; signed_slots bigint; generations bigint; provider_sum bigint; target_sum bigint;
  signed_digest text;
"""

_BODY = """-- Muse @stem@ (@card@). @title@
-- Review @review@
-- Private roster @roster@
-- Disabled registration SHA256 @registered@
@evidence_lines@BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse @stem@ (@card@) ';
  source_commit constant text := '@source@';
  model_id constant text := '@model@';
  slot_cap constant bigint := @cap@;
  caps constant jsonb := jsonb_build_object(model_id,slot_cap);
  batches text[];
  scopes text[];
  chosen text[];
  guard regprocedure;
  expected integer;
  body text;
@declare@BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE starts_with(purpose,label) ORDER BY scope_sha256 FOR UPDATE;
  SELECT array_agg(a.scope_sha256 ORDER BY i, part.ord) INTO scopes
    FROM generate_series(0,@blocks@-1) AS block(i)
    CROSS JOIN (VALUES (1,'canary',2),(2,'held',18)) AS part(ord,kind,n)
    JOIN arena_ops.approved_scopes a
      ON a.purpose=label||'@stem@'||lpad(i::text,3,'0')||' '||part.kind
     AND a.slot_count=part.n AND a.max_spend_microusd=part.n*slot_cap;
  chosen := @chosen@;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label))<>@windows@
     OR cardinality(scopes) IS DISTINCT FROM @windows@
     OR encode(sha256(convert_to(array_to_string(scopes,','),'UTF8')),'hex') IS DISTINCT FROM '@scope_pin@'
     OR encode(sha256(convert_to(array_to_string(scopes[1:@pilot_windows@],','),'UTF8')),'hex') IS DISTINCT FROM '@pilot_pin@'
     OR encode(sha256(convert_to(array_to_string(scopes[@pilot_windows@+1:],','),'UTF8')),'hex') IS DISTINCT FROM '@main_pin@'
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(chosen)) IS DISTINCT FROM @slots@
  THEN RAISE EXCEPTION '@stem@ original scopes differ'; END IF;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE starts_with(purpose,label) AND enabled
        AND scope_sha256<>ALL(chosen))<>@before@
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes[1:@before@]) AND enabled)<>@before@
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(chosen) AND enabled)
        NOT IN (0,cardinality(chosen))
  THEN RAISE EXCEPTION '@stem@ stage differs'; END IF;

  SELECT array_agg(batch_id ORDER BY (scenario_ids->>0) COLLATE "C") INTO batches
    FROM public.collection_batches WHERE (scenario_ids->>0) ~ '^@stem@[0-9]{3}-s1$';
  IF cardinality(batches) IS DISTINCT FROM @blocks@
     OR encode(sha256(convert_to(array_to_string(batches,','),'UTF8')),'hex') IS DISTINCT FROM '@batch_pin@'
     OR (SELECT count(*) FROM unnest(batches) WITH ORDINALITY AS x(bid,n)
         JOIN public.collection_batches b ON b.batch_id=x.bid
         JOIN public.collection_evaluation_rosters r ON r.batch_id=x.bid
         WHERE r.namespace='evaluation' AND r.purpose='evaluation_chat_v1'
           AND r.canary_slots=ARRAY[0,1] AND r.slot_caps=caps AND r.max_unique_requests=64
           AND r.route_map=jsonb_build_object(model_id,'@route@')
           AND b.harness_commit=source_commit AND b.mode='live' AND b.budgets=caps
           AND b.prices=jsonb_build_object(model_id,0) AND b.experiment_terms_hash='@terms@'
           AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
           AND b.scenario_ids=(SELECT jsonb_agg('@stem@'||lpad((x.n-1)::text,3,'0')||'-s'||i ORDER BY i)
                              FROM generate_series(1,20) i))<>@blocks@
  THEN RAISE EXCEPTION '@stem@ original batches or routes differ'; END IF;

  SELECT pg_get_expr(conbin,conrelid) INTO body FROM pg_constraint
   WHERE conrelid='public.collection_jobs'::regclass
     AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated;
  IF body IS NULL OR EXISTS (SELECT FROM unnest(batches) v WHERE cardinality(string_to_array(body,v))<>2)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
     OR NOT EXISTS (SELECT FROM pg_proc p
       WHERE p.oid='arena_ops.prioritize_registered_draws(text,boolean)'::regprocedure
         AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.proconfig=ARRAY['search_path=pg_catalog']
         AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='@priority@')
  THEN RAISE EXCEPTION '@stem@ registration or priority guard incomplete'; END IF;
  FOR guard,expected IN VALUES
    ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
    ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
    ('public.collection_reward_job_guard_v1()'::regprocedure,2),
    ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
    ('public.collection_held_evaluation_draws_v1()'::regprocedure,1),
    ('public.collection_evaluation_job_guard_v1()'::regprocedure,1),
    ('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure,2),
    ('public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure,0)
  LOOP
    SELECT p.prosrc INTO STRICT body FROM pg_proc p WHERE p.oid=guard AND p.proowner='lab_arena_owner'::regrole;
    IF EXISTS (SELECT FROM unnest(batches) v WHERE cardinality(string_to_array(body,v))<>1+expected)
    THEN RAISE EXCEPTION '@stem@ native admission differs in %',guard; END IF;
  END LOOP;

@checks@
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(chosen) AND NOT enabled;
  IF (SELECT array_agg(scope_sha256 ORDER BY array_position(scopes,scope_sha256)) FROM arena_ops.approved_scopes
      WHERE starts_with(purpose,label) AND enabled) IS DISTINCT FROM scopes[1:@after@]
  THEN RAISE EXCEPTION '@stem@ new approval inventory differs'; END IF;
END $release$;
COMMIT;
"""

_FIRST = """  IF EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
  THEN RAISE EXCEPTION '@stem@ already has activity'; END IF;
"""

_AFTER = """  pilot := batches[1:@pilot_blocks@];
  IF (SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))<>@pilot_windows@
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(scopes[1:@pilot_windows@]) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>@pilot_windows@
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>@jobs@
     OR (SELECT count(*) FROM public.collection_selected_slots
         WHERE batch_id=ANY(pilot) AND work_rank=0 AND draw_cap=slot_cap AND slot BETWEEN 0 AND 19)<>@jobs@
     OR EXISTS (SELECT FROM unnest(pilot) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>@jobs@
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>@jobs@
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>@jobs@
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>@jobs@
  THEN RAISE EXCEPTION '@stem@ requires only the approved original activity'; END IF;

  SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
         sum(bill.cost_microusd),sum(j.price_microusd),
         encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                  ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
    INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
    FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
    JOIN public.collection_calls c USING(job_id)
    JOIN public.collection_vault_dispatches d USING(job_id,request_id)
    JOIN public.collection_call_receipts bill USING(job_id,request_id)
   WHERE j.batch_id=ANY(pilot) AND j.slot BETWEEN 0 AND 19 AND j.attempt=1
     AND j.mode='live' AND j.network='finney' AND j.netuid=71
     AND j.harness_commit=source_commit AND j.model=model_id
     AND j.scenario_id=b.scenario_ids->>(j.slot::integer)
     AND j.status='accepted' AND j.finished_at IS NOT NULL AND j.artifact_sha256 IS NOT NULL
     AND j.quality='{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb
     AND j.deepline_key_id IS NULL AND j.budget_microusd=slot_cap AND j.reward_rate_bps=13000
     AND c.request_id='eval-0' AND c.provider='openrouter' AND c.key_id=j.openrouter_key_id
     AND c.reserved_microusd BETWEEN 1 AND slot_cap
     AND bill.http_status=200 AND bill.cost_microusd BETWEEN 1 AND c.reserved_microusd
     AND public.collection_verified_generator_bill_v1(j.job_id)
         =jsonb_build_object('calls',1,'cost_microusd',bill.cost_microusd)
     AND j.price_microusd=public.collection_pool_target_v1(j.job_id)
     AND j.price_microusd=(bill.cost_microusd*j.reward_rate_bps+9999)/10000
     AND length(d.receipt->>'signature')>0 AND length(d.receipt->>'public_key')>0
     AND d.receipt#>>'{document,boot_id}'=d.boot::text
     AND d.receipt#>>'{document,standing_job}'=j.job_id::text
     AND d.receipt#>>'{document,standing_request}'=c.request_id
     AND d.receipt#>>'{document,provider}'=c.provider
     AND d.receipt#>>'{document,outcome}'='response'
     AND d.receipt#>>'{document,request_sha256}'=c.request_hash
     AND d.receipt#>>'{document,response_sha256}'=bill.response_hash
     AND d.receipt#>>'{document,response_status}'=bill.http_status::text
     AND d.receipt#>>'{document,generation_id}'=bill.provider_id;
  IF signed_jobs<>@jobs@ OR signed_slots<>@jobs@ OR generations<>@jobs@
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION '@stem@ signed evidence, bill or target differs'; END IF;
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("--pilot-blocks", type=int, required=True)
    parser.add_argument("--stage", choices=("pilot", "main"), required=True)
    for name in ("export", "receipts"):
        parser.add_argument("--" + name)
    for name in ("provider", "target"):
        parser.add_argument("--" + name, type=int)
    args = parser.parse_args(argv)
    evidence = {k: getattr(args, k) for k in ("export", "receipts", "provider", "target")}
    given = [v is not None for v in evidence.values()]
    if any(given) and not all(given):
        parser.error("main needs all four verified figures")
    try:
        print(render(args.registration.read_text(), pilot_blocks=args.pilot_blocks, stage=args.stage,
                     evidence=evidence if all(given) else None), end="")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
