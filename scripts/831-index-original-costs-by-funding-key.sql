-- Maintain two derived totals from the existing append-only requests and priced
-- receipts. A missing or incomplete total leaves the exact grant ledger in charge.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='30s';

DO $preflight$
BEGIN
 IF NOT EXISTS(SELECT FROM pg_proc p
   WHERE p.oid='public.collection_clipped_signed_room_v1(uuid,bigint,uuid)'::regprocedure
     AND p.proowner='lab_arena_owner'::regrole AND NOT p.prosecdef AND p.provolatile='s'
     AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex') IN (
       '7ff6b5d7217bc4ff060ee226ae777d0f620681c0ad3d62d597dfa2252a3d7c6a',
       '5ae17cb4f3d52a6600fe43d2d5822b6a92c60ac188265ea99484d76fd1036b08')) THEN
   RAISE EXCEPTION 'unexpected signed funding proof';
 END IF;
END $preflight$;

-- Readers continue throughout. The snapshot and all three ledger hooks become
-- visible together; neither a reservation nor a late invoice can fall between them.
LOCK TABLE public.collection_keys,public.collection_calls,public.collection_call_receipts
 IN SHARE ROW EXCLUSIVE MODE;
CREATE TEMP TABLE initial_cost_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;
CREATE TABLE IF NOT EXISTS public.collection_key_cost_totals (
 key_id uuid PRIMARY KEY REFERENCES public.collection_keys(key_id),
 settled_microusd numeric,
 unresolved_microusd numeric,
 CHECK ((settled_microusd IS NULL)=(unresolved_microusd IS NULL)),
 CHECK (settled_microusd>=0 AND unresolved_microusd>=0)
);
ALTER TABLE public.collection_key_cost_totals OWNER TO lab_arena_owner;
ALTER TABLE public.collection_key_cost_totals ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_key_cost_totals FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;

INSERT INTO public.collection_key_cost_totals AS t(key_id,settled_microusd,unresolved_microusd)
 SELECT k.key_id,coalesce(b.settled,0),coalesce(b.unresolved,0)
 FROM public.collection_keys k LEFT JOIN (
   SELECT c.key_id,sum(r.cost_microusd) settled,
          sum(c.reserved_microusd) FILTER(WHERE r.cost_microusd IS NULL) unresolved
   FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
   WHERE c.key_id IS NOT NULL GROUP BY c.key_id
 ) b USING(key_id)
 ON CONFLICT(key_id) DO UPDATE SET settled_microusd=excluded.settled_microusd,
                                  unresolved_microusd=excluded.unresolved_microusd
 WHERE (t.settled_microusd,t.unresolved_microusd) IS DISTINCT FROM
       (excluded.settled_microusd,excluded.unresolved_microusd);

CREATE OR REPLACE FUNCTION public.collection_track_original_key_cost_v1() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $track$
DECLARE payer uuid; original bigint;
BEGIN
 IF TG_RELID='public.collection_keys'::regclass THEN
   INSERT INTO public.collection_key_cost_totals VALUES(NEW.key_id,0,0);
 ELSIF TG_RELID='public.collection_calls'::regclass THEN
   UPDATE public.collection_key_cost_totals
     SET unresolved_microusd=unresolved_microusd+NEW.reserved_microusd WHERE key_id=NEW.key_id;
 ELSIF TG_RELID='public.collection_call_receipts'::regclass THEN
   -- The original receipt guard permits exactly one NULL-to-priced transition.
   IF TG_OP='UPDATE' AND OLD.cost_microusd IS NOT NULL THEN RETURN NEW; END IF;
   SELECT c.key_id,c.reserved_microusd INTO STRICT payer,original
     FROM public.collection_calls c WHERE (c.job_id,c.request_id)=(NEW.job_id,NEW.request_id);
   IF payer IS NOT NULL THEN
     -- A damaged summary cannot prevent recording the original invoice.
     -- NULL disables its use for every later claim until a verified rebuild.
     UPDATE public.collection_key_cost_totals SET
       settled_microusd=CASE WHEN unresolved_microusd>=original THEN settled_microusd+NEW.cost_microusd END,
       unresolved_microusd=CASE WHEN unresolved_microusd>=original THEN unresolved_microusd-original END
       WHERE key_id=payer;
   END IF;
 ELSE
   RAISE EXCEPTION 'unexpected original cost source';
 END IF;
 RETURN NEW;
END $track$;
ALTER FUNCTION public.collection_track_original_key_cost_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_track_original_key_cost_v1()
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
CREATE OR REPLACE TRIGGER collection_start_key_costs AFTER INSERT ON public.collection_keys
 FOR EACH ROW EXECUTE FUNCTION public.collection_track_original_key_cost_v1();
CREATE OR REPLACE TRIGGER collection_add_original_reservation AFTER INSERT ON public.collection_calls
 FOR EACH ROW WHEN(NEW.key_id IS NOT NULL) EXECUTE FUNCTION public.collection_track_original_key_cost_v1();
CREATE OR REPLACE TRIGGER collection_price_original_reservation AFTER INSERT OR UPDATE OF cost_microusd ON public.collection_call_receipts
 FOR EACH ROW WHEN(NEW.cost_microusd IS NOT NULL) EXECUTE FUNCTION public.collection_track_original_key_cost_v1();

DO $proof$
DECLARE
 f regprocedure:='public.collection_clipped_signed_room_v1(uuid,bigint,uuid)'::regprocedure;
 allowed regprocedure:='public.collection_track_original_key_cost_v1()'::regprocedure;
 body text; attrs jsonb; prefix text:='     -- Reservations cover small invoices'; suffix text:='     INTO bound;';
 a int; b int;
 new_bound text:=$bound$     WITH family AS MATERIALIZED (
       SELECT h.key_id,t.settled_microusd,t.unresolved_microusd
       FROM public.collection_keys k JOIN public.collection_keys h
         ON (h.provider,h.fingerprint)=(k.provider,k.fingerprint)
       LEFT JOIN public.collection_key_cost_totals t ON t.key_id=h.key_id
       WHERE k.key_id=p_key
     )
     SELECT CASE WHEN count(*)=count(f.settled_microusd) AND count(*)>0
       AND current_setting('session_replication_role')<>'replica'
       AND (SELECT count(*) FROM pg_trigger hooks
            WHERE hooks.tgfoid='public.collection_track_original_key_cost_v1()'::regprocedure
              AND hooks.tgenabled IN ('O','A')
              AND (hooks.tgrelid,hooks.tgname) IN (
                  ('public.collection_keys'::regclass,'collection_start_key_costs'),
                  ('public.collection_calls'::regclass,'collection_add_original_reservation'),
                  ('public.collection_call_receipts'::regclass,'collection_price_original_reservation')))=3
       AND (SELECT count(*) FROM pg_trigger original WHERE original.tgenabled IN ('O','A')
            AND (original.tgrelid,original.tgname,original.tgfoid) IN (
              ('public.collection_calls'::regclass,'collection_calls_immutable',
               'public.lab_arena_append_only_v1()'::regprocedure),
              ('public.collection_call_receipts'::regclass,'collection_receipts_immutable',
               'public.collection_verified_late_cost_v1()'::regprocedure)))=2 THEN
       sum(f.unresolved_microusd + CASE WHEN f.key_id=p_key THEN f.settled_microusd ELSE 0 END)
       -- Historic non-standing unknowns are in the totals. Cover the original
       -- standing index too, even if imported history is present in both.
       + CASE WHEN count(*)>1 THEN (
         SELECT coalesce(sum(c.reserved_microusd),0)
         FROM public.collection_unsettled_standing_calls u
         JOIN public.collection_calls c USING(job_id,request_id)
         WHERE c.key_id IN (SELECT key_id FROM family WHERE key_id<>p_key)
       ) ELSE 0 END
       + (SELECT coalesce(sum(j.budget_microusd),0) FROM public.collection_jobs j
             WHERE j.openrouter_key_id=p_key AND j.status='running')
     END INTO bound FROM family f;$bound$;
BEGIN
 SELECT pg_get_functiondef(f),to_jsonb(p)-'prosrc' INTO STRICT body,attrs FROM pg_proc p WHERE oid=f;
 IF strpos(body,'public.collection_key_cost_totals')=0 THEN
   a:=strpos(body,prefix);b:=strpos(body,suffix);
   IF a=0 OR b<=a OR cardinality(string_to_array(body,suffix))<>2 THEN RAISE EXCEPTION 'unexpected funding bound'; END IF;
   body:=overlay(body placing new_bound from a for b-a+length(suffix));
   EXECUTE body;
 END IF;
 IF NOT EXISTS(SELECT FROM pg_proc p WHERE p.oid=f AND to_jsonb(p)-'prosrc'=attrs
    AND encode(sha256(convert_to(p.prosrc,'UTF8')),'hex')='5ae17cb4f3d52a6600fe43d2d5822b6a92c60ac188265ea99484d76fd1036b08') OR
    (SELECT count(*) FROM pg_trigger WHERE tgfoid=allowed AND tgenabled IN ('O','A')
     AND (tgrelid,tgname) IN (('public.collection_keys'::regclass,'collection_start_key_costs'),
       ('public.collection_calls'::regclass,'collection_add_original_reservation'),
       ('public.collection_call_receipts'::regclass,'collection_price_original_reservation')))<>3 THEN
   RAISE EXCEPTION 'unexpected original cost index or funding authority';
 END IF;
 IF NOT (SELECT had_create FROM pg_temp.initial_cost_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM
    (SELECT nspacl FROM pg_temp.initial_cost_acl) THEN RAISE EXCEPTION 'schema privileges changed'; END IF;
END $proof$;
COMMIT;
