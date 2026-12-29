-- No appointment or key. Only a separate, reviewed production release can grant
-- the two restricted procedures to an independent, non-inheriting reviewer.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='2s';
SET LOCAL statement_timeout='20s';
CREATE TEMP TABLE review1276_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE FUNCTION public.muse_review_active_v1(p_epoch bigint,p_release text) RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $fn$
 SELECT EXISTS (
   SELECT FROM public.muse_reigns r JOIN public.muse_round_authority a USING(round_id)
   JOIN pg_roles p ON p.rolname='arena_muse_reviewer'
   WHERE p.rolcanlogin AND NOT (p.rolsuper OR p.rolinherit OR p.rolreplication OR p.rolbypassrls
                               OR p.rolcreaterole OR p.rolcreatedb)
     AND NOT EXISTS(SELECT FROM pg_auth_members WHERE roleid=p.oid OR member=p.oid)
     AND has_function_privilege(p.oid,'public.muse_review_frame_v1(bigint)','EXECUTE')
     AND has_function_privilege(p.oid,'public.muse_review_authorize_v1(jsonb,jsonb,text,bigint)','EXECUTE')
     AND NOT has_function_privilege(p.oid,'public.muse_review_frame_v1(bigint)','EXECUTE WITH GRANT OPTION')
     AND NOT has_function_privilege(p.oid,'public.muse_review_authorize_v1(jsonb,jsonb,text,bigint)','EXECUTE WITH GRANT OPTION')
     AND NOT EXISTS(SELECT FROM unnest(ARRAY['public.muse_epoch_authorizations','public.muse_reigns',
                'public.muse_signed_entries','public.muse_round_authority','public.lab_arena_accepted_weight_states',
                'public.collection_epoch_capacity']) t
              WHERE has_table_privilege(p.oid,t,'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
                  OR has_any_column_privilege(p.oid,t,'SELECT,INSERT,UPDATE,REFERENCES'))
     -- A login grant is not a heartbeat. A live independent connection must
     -- have explicitly armed this epoch. Disconnect releases its session lock.
     AND EXISTS (SELECT FROM pg_locks l JOIN pg_stat_activity b ON b.pid=l.pid
       WHERE b.usesysid=p.oid AND b.datname=current_database() AND l.locktype='advisory'
         AND l.classid=71591359 AND l.objsubid=2 AND l.objid::bigint=p_epoch
         AND l.granted AND l.mode='ExclusiveLock')
     AND NOT has_function_privilege(p.oid,'public.lab_arena_publish_weight_state_v1(text,integer,bigint,text,jsonb)','EXECUTE')
     AND r.release_sha256=p_release AND a.release_sha256=p_release AND r.retired_at IS NULL
     AND a.frozen_at IS NOT NULL AND a.stopped_at IS NULL AND p_epoch>=r.first_epoch AND p_epoch<r.end_epoch
 )
$fn$;

CREATE FUNCTION public.muse_review_phase_v1(p_epoch bigint,p_release text,p_key text) RETURNS text
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $fn$
 SELECT CASE
  WHEN NOT EXISTS (SELECT FROM public.muse_reigns WHERE release_sha256=p_release AND reviewer_key_hash=p_key)
    OR NOT public.muse_review_active_v1(p_epoch,p_release)
    OR EXISTS (SELECT FROM public.muse_epoch_authorizations WHERE epoch=p_epoch)
    THEN 'ordinary'
  WHEN EXISTS (SELECT FROM pg_locks l JOIN pg_stat_activity b ON b.pid=l.pid
       WHERE EXISTS(SELECT FROM pg_locks a WHERE a.pid=l.pid AND a.locktype='advisory' AND a.classid=71591359
             AND a.objsubid=2 AND a.objid=l.objid AND a.granted AND a.mode='ExclusiveLock')
       AND b.usename='arena_muse_reviewer' AND b.datname=current_database() AND l.locktype='advisory'
         AND l.classid=71591360 AND l.objsubid=2 AND l.objid::bigint=p_epoch
         AND l.granted AND l.mode='ExclusiveLock') THEN 'pricing'
  ELSE 'proving' END
$fn$;

CREATE FUNCTION public.muse_review_frame_v1(p_epoch bigint) RETURNS jsonb
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $fn$
DECLARE
 r public.muse_reigns;
 c public.collection_epoch_capacity;
 w public.lab_arena_accepted_weight_states;
 prior public.lab_arena_accepted_weight_states;
 matured public.lab_arena_accepted_weight_states;
 g public.muse_epoch_authorizations;
 debt jsonb;
 basis jsonb;
 reserve bigint;
 frame jsonb;
BEGIN
 IF session_user<>'arena_muse_reviewer' THEN RAISE EXCEPTION 'wrong independent principal'; END IF;
 SELECT * INTO STRICT r FROM public.muse_reigns WHERE p_epoch>=first_epoch AND p_epoch<end_epoch AND retired_at IS NULL;
 IF NOT public.muse_review_active_v1(p_epoch,r.release_sha256) THEN RAISE EXCEPTION 'inactive appointment'; END IF;
 SELECT * INTO w FROM public.lab_arena_accepted_weight_states
   WHERE network='finney' AND netuid=71 AND epoch>=p_epoch ORDER BY epoch LIMIT 1;
 IF FOUND THEN
   RETURN jsonb_build_object('status','accepted','epoch',w.epoch,'state',w.state_doc);
 END IF;
 SELECT * INTO g FROM public.muse_epoch_authorizations WHERE epoch=p_epoch;
 IF FOUND THEN
   RETURN jsonb_build_object('status','consumed','epoch',p_epoch,'award',g.award);
 END IF;
 SELECT * INTO STRICT prior FROM public.lab_arena_accepted_weight_states
  WHERE network='finney' AND netuid=71 AND epoch=p_epoch-1;
 SELECT * INTO STRICT matured FROM public.lab_arena_accepted_weight_states
  WHERE network='finney' AND netuid=71 AND epoch=p_epoch-2;
 SELECT * INTO c FROM public.collection_epoch_capacity ORDER BY epoch DESC LIMIT 1;
 IF NOT FOUND OR c.epoch<>p_epoch OR c.validated_at NOT BETWEEN statement_timestamp()-interval '5 minutes'
     AND statement_timestamp() OR c.boundary IS DISTINCT FROM (prior.state_doc->>'valid_until_block')::bigint+1
 THEN c.valuation:=NULL; END IF;
 IF EXISTS(SELECT FROM public.tool_market_calls t WHERE t.owed_cap_microusd>0
   AND NOT EXISTS (SELECT FROM public.tool_market_call_settlements s WHERE s.call_id=t.call_id))
 THEN RAISE EXCEPTION 'pending supplier liability'; END IF;
 SELECT coalesce(jsonb_object_agg(miner,remaining),'{}') INTO debt
   FROM public.tool_market__outstanding_v1(p_epoch);
 basis:=public.collection_reward_quotes_v1(p_epoch);
 reserve:=public.collection_epoch_liability_v1(p_epoch);
 IF reserve IS NULL OR reserve<0 OR basis IS NULL THEN RAISE EXCEPTION 'unknown obligations'; END IF;
 frame:=jsonb_build_object('status',CASE WHEN c.valuation IS NULL THEN 'proving' ELSE 'open' END,'epoch',p_epoch,'valuation',c.valuation,'winner',r.winner,
          'release',r.release_sha256,'first',r.first_epoch,'end',r.end_epoch,'reviewer',r.reviewer_key_hash,
          'prior',prior.state_doc,'matured',matured.state_doc,'quotes',basis,'suppliers',debt,
          'reserve',greatest(reserve,r.reserve_floor_microusd));
 RETURN frame||jsonb_build_object('frame_sha256',public.muse_digest_v1(frame));
END
$fn$;

CREATE FUNCTION public.muse_review_authorize_v1(p_award jsonb,p_receipt jsonb,p_frame text,p_until bigint)
 RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog SET lock_timeout='1s' AS $fn$
DECLARE
 q bigint:=(p_award->>'epoch')::bigint;
 view_now jsonb;
 old public.muse_epoch_authorizations;
BEGIN
 IF session_user<>'arena_muse_reviewer' OR current_setting('transaction_isolation')<>'read committed'
    OR NOT pg_try_advisory_xact_lock(hashtextextended('collection_reward_epoch:'||q::text,0))
    OR NOT pg_try_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))
    OR NOT pg_try_advisory_xact_lock(hashtextextended('tool_market:emission-issuance',0))
 THEN RAISE EXCEPTION 'reviewer or current scope unavailable'; END IF;
 SELECT * INTO old FROM public.muse_epoch_authorizations WHERE epoch=q;
 IF FOUND THEN
   IF old.award=p_award AND old.settlement=p_receipt THEN RETURN old.award; END IF;
   RAISE EXCEPTION 'different authorization already consumed';
 END IF;
 IF (SELECT count(DISTINCT l.classid) FROM pg_locks l
        WHERE l.pid=pg_backend_pid() AND l.locktype='advisory' AND l.classid IN (71591359,71591360)
          AND l.objsubid=2 AND l.objid::bigint=q AND l.granted AND l.mode='ExclusiveLock') <> 2
 THEN RAISE EXCEPTION 'not the active reviewer connection'; END IF;
 view_now:=public.muse_review_frame_v1(q);
 IF view_now->>'status' IS DISTINCT FROM 'open' OR p_frame IS NULL OR
    view_now->>'frame_sha256' IS DISTINCT FROM p_frame OR
    NOT p_award @> (view_now->'winner') OR
    p_award->'reserve_microusd' IS DISTINCT FROM view_now->'reserve'
    OR p_receipt->'block_hash' IS DISTINCT FROM view_now#>'{valuation,block_hash}'
    OR p_receipt->'boundary' IS DISTINCT FROM view_now#>'{valuation,block}'
    OR p_until IS NULL OR p_until NOT BETWEEN extract(epoch from clock_timestamp())+1 AND
        extract(epoch from clock_timestamp())+540
 THEN RAISE EXCEPTION 'changed or expired review'; END IF;
 INSERT INTO public.muse_epoch_authorizations(epoch,round_id,award,settlement,expires_at)
 VALUES(q,p_award->>'round_id',p_award,p_receipt,least(to_timestamp(p_until),clock_timestamp()+interval '120 seconds'));
 RETURN p_award;
END
$fn$;

DO $restore$
DECLARE f regprocedure;
BEGIN
 FOREACH f IN ARRAY ARRAY[
   'public.muse_review_active_v1(bigint,text)'::regprocedure,
   'public.muse_review_phase_v1(bigint,text,text)'::regprocedure,
   'public.muse_review_frame_v1(bigint)'::regprocedure,
   'public.muse_review_authorize_v1(jsonb,jsonb,text,bigint)'::regprocedure]
 LOOP
  EXECUTE format('ALTER FUNCTION %s OWNER TO lab_arena_owner',f);
  EXECUTE format('REVOKE ALL ON FUNCTION %s FROM PUBLIC,anon,authenticated,service_role,lab_arena_service',f);
  IF EXISTS(SELECT FROM pg_proc p CROSS JOIN LATERAL aclexplode(coalesce(p.proacl,acldefault('f',p.proowner))) a
            WHERE p.oid=f AND a.grantee<>p.proowner)
  THEN RAISE EXCEPTION 'unexpected inherited reviewer grant'; END IF;
 END LOOP;
 IF NOT (SELECT had_create FROM pg_temp.review1276_acl) THEN
   REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
   IS DISTINCT FROM (SELECT nspacl FROM pg_temp.review1276_acl)
 THEN RAISE EXCEPTION 'schema ACL changed'; END IF;
END
$restore$;
GRANT EXECUTE ON FUNCTION public.muse_review_phase_v1(bigint,text,text) TO lab_arena_service;
NOTIFY pgrst, 'reload schema';
COMMIT;
