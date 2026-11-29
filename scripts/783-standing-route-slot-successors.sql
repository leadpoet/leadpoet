-- Move an unclaimed standing draw to an equivalent approved provider manifest.
-- The original remains replayable. Every unselected successor slot is closed.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
CREATE TEMP TABLE route_slot_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE public.collection_standing_route_slots (
 source_batch text NOT NULL CHECK(source_batch ~ '^pool-[0-9a-f]{64}$'),
 successor_batch text NOT NULL CHECK(successor_batch ~ '^pool-[0-9a-f]{64}$' AND successor_batch<>source_batch),
 slot integer NOT NULL CHECK(slot BETWEEN 0 AND 4095),
 scenario text NOT NULL,
 model text NOT NULL CHECK(model='deepseek/deepseek-v4-pro-0813'),
 source_route text NOT NULL CHECK(source_route IN ('coreweave/fp8','deepinfra/fp8')),
 successor_route text NOT NULL CHECK(successor_route IN ('coreweave/fp8','deepinfra/fp8') AND successor_route<>source_route),
 budget_microusd bigint NOT NULL CHECK(budget_microusd>0),
 PRIMARY KEY(source_batch,slot), UNIQUE(successor_batch,slot)
);
ALTER TABLE public.collection_standing_route_slots OWNER TO lab_arena_owner;
ALTER TABLE public.collection_standing_route_slots ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_standing_route_slots FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
CREATE TRIGGER route_slot_immutable BEFORE UPDATE OR DELETE ON public.collection_standing_route_slots
 FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();

CREATE FUNCTION public.collection_check_standing_route_slot_v1() RETURNS trigger
 LANGUAGE plpgsql SET search_path=pg_catalog AS $guard$
BEGIN
 IF current_setting('transaction_isolation')<>'read committed' THEN RAISE EXCEPTION 'standing route registration requires read committed'; END IF;
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 IF EXISTS (SELECT FROM public.collection_standing_route_slots r
    WHERE (r.source_batch=NEW.source_batch AND (r.successor_batch,r.model,r.source_route,r.successor_route)
         IS DISTINCT FROM (NEW.successor_batch,NEW.model,NEW.source_route,NEW.successor_route))
       OR (r.successor_batch=NEW.successor_batch AND r.source_batch<>NEW.source_batch)
       OR r.successor_batch=NEW.source_batch OR r.source_batch=NEW.successor_batch) THEN
    RAISE EXCEPTION 'conflicting standing route successor';
 END IF;
 IF EXISTS (SELECT FROM public.collection_jobs j WHERE j.batch_id IN (NEW.source_batch,NEW.successor_batch)
     AND j.slot=NEW.slot) THEN RAISE EXCEPTION 'standing draw already issued'; END IF;
 -- If the proposed successor was an independently opened pack, unused slots are
 -- insufficient: treating it as a replacement would rewrite its provenance.
 IF EXISTS (SELECT FROM public.collection_jobs j WHERE j.batch_id=NEW.successor_batch AND NOT EXISTS
    (SELECT FROM public.collection_standing_route_slots r WHERE r.successor_batch=j.batch_id AND r.slot=j.slot)) THEN
   RAISE EXCEPTION 'successor has unrelated issued work';
 END IF;
 RETURN NEW;
END $guard$;
ALTER FUNCTION public.collection_check_standing_route_slot_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_check_standing_route_slot_v1() FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
CREATE TRIGGER check_route_slot BEFORE INSERT ON public.collection_standing_route_slots
 FOR EACH ROW EXECUTE FUNCTION public.collection_check_standing_route_slot_v1();

DO $allocator$
DECLARE
 f regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 body text; attrs jsonb;
 marker text := 'AND NOT EXISTS(SELECT FROM public.collection_jobs claimed WHERE claimed.batch_id=p_batch AND claimed.slot=candidate.slot)';
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p
 WHERE p.oid=f AND p.prosecdef AND p.proowner='lab_arena_owner'::regrole;
 IF cardinality(string_to_array(body,marker))<>2 OR position('collection_selected_slots' IN body)=0 THEN
   RAISE EXCEPTION 'unexpected governed standing allocator';
 END IF;
 EXECUTE replace(body,marker,marker||$filter$
      AND NOT EXISTS (SELECT FROM public.collection_standing_route_slots r WHERE r.source_batch=p_batch AND r.slot=candidate.slot)
      AND ((NOT (p_routes ? '_standing_route_parent') AND NOT EXISTS (SELECT FROM public.collection_standing_route_slots r WHERE r.successor_batch=p_batch))
           OR EXISTS (SELECT FROM public.collection_standing_route_slots r WHERE r.successor_batch=p_batch AND r.slot=candidate.slot
              AND r.source_batch=p_routes->>'_standing_route_parent' AND r.scenario=p_scenarios->>candidate.slot AND r.model=p_models->>candidate.slot
              AND r.successor_route=p_routes->>r.model AND r.budget_microusd=(p_budgets->>r.model)::bigint
              AND NOT EXISTS (SELECT FROM public.collection_jobs prior WHERE prior.batch_id=r.source_batch AND prior.slot=r.slot)))$filter$);
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs THEN RAISE EXCEPTION 'allocator authority changed'; END IF;
 IF NOT (SELECT had_create FROM pg_temp.route_slot_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM (SELECT nspacl FROM pg_temp.route_slot_acl) THEN
   RAISE EXCEPTION 'schema privileges changed';
 END IF;
END $allocator$;
COMMIT;
