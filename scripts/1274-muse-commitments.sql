-- One reviewed release per immutable registration period. Empty at install.
-- No private adapter material, payer information, challenge answers or billing access.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='20s';
CREATE TEMP TABLE muse_prior_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;
CREATE TABLE public.muse_round_authority (
 round_id text PRIMARY KEY CHECK (round_id ~ '^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$'),
 release_sha256 text NOT NULL UNIQUE CHECK (release_sha256 ~ '^[0-9a-f]{64}$'),
 opens bigint NOT NULL CHECK (opens>0),
 closes bigint NOT NULL CHECK (closes>opens),
 stopped_at timestamptz,
 frozen_at timestamptz CHECK (isfinite(frozen_at) AND extract(epoch FROM frozen_at)>=closes)
);
CREATE TABLE public.muse_signed_entries (
 round_id text NOT NULL REFERENCES public.muse_round_authority,
 hotkey text NOT NULL, owner_key text NOT NULL, uid integer NOT NULL CHECK (uid>0 AND uid<65536),
 commitment text NOT NULL CHECK (commitment ~ '^[0-9a-f]{64}$'),
 original jsonb NOT NULL, receipt jsonb NOT NULL,
 PRIMARY KEY(round_id,hotkey), UNIQUE(round_id,owner_key), UNIQUE(round_id,uid), UNIQUE(commitment)
);
ALTER TABLE public.muse_round_authority OWNER TO lab_arena_owner;
ALTER TABLE public.muse_signed_entries OWNER TO lab_arena_owner;
ALTER TABLE public.muse_round_authority ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.muse_signed_entries ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.muse_round_authority,public.muse_signed_entries FROM
 PUBLIC,anon,authenticated,service_role,lab_arena_service;

CREATE FUNCTION public.muse_commit_v1(p_request jsonb,p_block bigint,p_hash text)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog SET lock_timeout='2s' AS $commit$
DECLARE
 policy public.muse_round_authority;
 old public.muse_signed_entries;
 item jsonb:=p_request->'terms';
 k text:=item->>'hotkey';
 u text:=item->>'owner';
 pin text:=item->>'commitment';
 issued bigint;
 proof jsonb;
BEGIN
 -- The operator authenticates the miner and verifies the exact owner and validator
 -- permit against a fresh finalized graph before this single restricted RPC.
 IF p_request IS NULL OR jsonb_typeof(p_request)<>'object' OR item IS NULL
  OR jsonb_typeof(item)<>'object' OR pg_column_size(p_request)>8192
  OR p_request - ARRAY['terms','consent'] <> '{}'::jsonb
  OR item - ARRAY['round_id','release_sha256','previous','parent','reference','hotkey','owner','uid','commitment'] <> '{}'::jsonb
  OR NOT (item ?& ARRAY['round_id','release_sha256','previous','parent','reference','hotkey','owner','uid','commitment'])
  OR coalesce(p_request->>'consent','') !~ '^[a-f0-9]{128}$'
  OR coalesce(k,'') !~ '^[1-9A-HJ-NP-Za-km-z]{48}$'
  OR coalesce(u,'') !~ '^[1-9A-HJ-NP-Za-km-z]{48}$' OR k=u
  OR p_block IS NULL OR p_block<=0 OR coalesce(p_hash,'') !~ '^0x[0-9a-f]{64}$'
 THEN RAISE EXCEPTION 'invalid commitment'; END IF;
 SELECT * INTO STRICT policy FROM public.muse_round_authority
 WHERE round_id=item->>'round_id' AND release_sha256=item->>'release_sha256' FOR UPDATE;
 IF policy.frozen_at IS NOT NULL THEN RAISE EXCEPTION 'roster frozen'; END IF;
 SELECT * INTO old FROM public.muse_signed_entries WHERE round_id=policy.round_id AND hotkey=k;
 IF FOUND THEN
  IF old.original IS DISTINCT FROM p_request THEN RAISE EXCEPTION 'commitment changed'; END IF;
  RETURN old.receipt;
 END IF;
 issued:=floor(extract(epoch FROM clock_timestamp()))::bigint;
 IF policy.stopped_at IS NOT NULL OR issued<policy.opens OR issued>=policy.closes
  OR (SELECT count(*) FROM public.muse_signed_entries WHERE round_id=policy.round_id)>=8
  OR EXISTS(SELECT FROM public.muse_signed_entries WHERE round_id=policy.round_id
              AND (hotkey IN(k,u) OR owner_key IN(k,u)))
 THEN RAISE EXCEPTION 'round not accepting'; END IF;
 proof:=jsonb_build_object('schema','sn71.glimmer.commitment.v1','round_id',policy.round_id,
    'release_sha256',policy.release_sha256,'hotkey',k,'commitment',pin,'accepted_at',issued,
    'block',p_block,'block_hash',p_hash);
 INSERT INTO public.muse_signed_entries VALUES
    (policy.round_id,k,u,(item->>'uid')::integer,pin,p_request,proof);
 RETURN proof;
END
$commit$;
ALTER FUNCTION public.muse_commit_v1(jsonb,bigint,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.muse_commit_v1(jsonb,bigint,text) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.muse_commit_v1(jsonb,bigint,text) TO lab_arena_service;
-- A reviewed local release cannot open the gateway without matching live authority.
CREATE FUNCTION public.muse_registration_open_v1(p_round text,p_pin text,p_opens bigint,p_closes bigint)
RETURNS boolean LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $status$
 SELECT EXISTS (
  SELECT FROM public.muse_round_authority a
   WHERE a.round_id=p_round AND a.release_sha256=p_pin AND a.opens=p_opens AND a.closes=p_closes
     AND a.stopped_at IS NULL AND a.frozen_at IS NULL
     AND a.opens<=extract(epoch FROM statement_timestamp()) AND a.closes>extract(epoch FROM statement_timestamp())
     AND (SELECT count(*) FROM public.muse_signed_entries e WHERE e.round_id=a.round_id)<8
 )
$status$;
-- No roster reads or new admission. Require the exact original signature as well as every term.
CREATE FUNCTION public.muse_receipt_v1(p_request jsonb)
RETURNS jsonb LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $receipt$
 SELECT jsonb_build_object('original',e.original,'receipt',e.receipt)
 FROM public.muse_signed_entries e JOIN public.muse_round_authority a USING(round_id)
 WHERE e.round_id=p_request#>>'{terms,round_id}' AND e.hotkey=p_request#>>'{terms,hotkey}'
   AND e.original=p_request AND a.release_sha256=p_request#>>'{terms,release_sha256}'
$receipt$;
ALTER FUNCTION public.muse_registration_open_v1(text,text,bigint,bigint) OWNER TO lab_arena_owner;
ALTER FUNCTION public.muse_receipt_v1(jsonb) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.muse_registration_open_v1(text,text,bigint,bigint),
 public.muse_receipt_v1(jsonb) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.muse_registration_open_v1(text,text,bigint,bigint),
 public.muse_receipt_v1(jsonb) TO lab_arena_service;
-- Commit this fence before issuing the snapshot. The row lock waits for any prior
-- admission and the independent snapshot reader must observe the committed fence.
CREATE FUNCTION public.muse_freeze_roster_v1(p_release text)
RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog SET lock_timeout='2s' AS $freeze$
DECLARE
 policy public.muse_round_authority;
BEGIN
 SELECT * INTO STRICT policy FROM public.muse_round_authority WHERE release_sha256=p_release FOR UPDATE;
 IF policy.stopped_at IS NOT NULL OR extract(epoch FROM clock_timestamp())<policy.closes
 THEN RAISE EXCEPTION 'cutoff pending or round stopped'; END IF;
 IF policy.frozen_at IS NULL THEN
   UPDATE public.muse_round_authority SET frozen_at=clock_timestamp()
   WHERE round_id=policy.round_id RETURNING * INTO STRICT policy;
 END IF;
 RETURN jsonb_build_object('round_id',policy.round_id,'release_sha256',policy.release_sha256,
                           'frozen_at',policy.frozen_at,'count',(SELECT count(*) FROM public.muse_signed_entries
                           WHERE round_id=policy.round_id));
END
$freeze$;
ALTER FUNCTION public.muse_freeze_roster_v1(text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.muse_freeze_roster_v1(text) FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.muse_freeze_roster_v1(text) TO lab_arena_service;
DO $restore$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.muse_prior_acl) THEN
   REVOKE CREATE ON SCHEMA public FROM lab_arena_owner;
 END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
   IS DISTINCT FROM (SELECT nspacl FROM pg_temp.muse_prior_acl)
 THEN RAISE EXCEPTION 'public schema authority changed'; END IF;
END
$restore$;
NOTIFY pgrst,'reload schema';
COMMIT;
