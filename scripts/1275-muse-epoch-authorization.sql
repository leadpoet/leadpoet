-- Finney 71 only. No release, reviewer, entry, winner, grant or accepted state is installed.
-- Only reviewed owner migrations may insert evidence. Reviewers verify the independent
-- signatures and the result archive outside PostgreSQL. Neither RPC can create authority.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='2s';
SET LOCAL statement_timeout='20s';
CREATE TEMP TABLE muse1275_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE public.muse_reigns (
 round_id text PRIMARY KEY REFERENCES public.muse_round_authority,
 release_sha256 text NOT NULL UNIQUE CHECK(release_sha256 ~ '^[0-9a-f]{64}$'),
 first_epoch bigint NOT NULL UNIQUE CHECK(first_epoch>=2),
 end_epoch bigint NOT NULL CHECK(end_epoch>first_epoch AND end_epoch<=first_epoch+140),
 reserve_floor_microusd bigint NOT NULL CHECK(reserve_floor_microusd>0),
 reviewer_key_hash text NOT NULL CHECK(reviewer_key_hash ~ '^sha256:[0-9a-f]{64}$'),
 winner jsonb NOT NULL CHECK(jsonb_typeof(winner)='object' AND
   winner ?& ARRAY['round_id','uid','hotkey','owner','score_sha256','confirmation_sha256','evidence_sha256','eligibility_sha256']
   AND winner - ARRAY['round_id','uid','hotkey','owner','score_sha256','confirmation_sha256','evidence_sha256','eligibility_sha256']='{}'),
 retired_at timestamptz CHECK(isfinite(retired_at))
);
CREATE UNIQUE INDEX muse_single_active_reign ON public.muse_reigns ((true)) WHERE retired_at IS NULL;
CREATE UNIQUE INDEX muse_single_result ON public.muse_reigns ((winner->>'evidence_sha256'));
CREATE TABLE public.muse_epoch_authorizations (
 epoch bigint PRIMARY KEY CHECK(epoch>=2),
 round_id text NOT NULL REFERENCES public.muse_reigns,
 award jsonb NOT NULL CHECK(jsonb_typeof(award)='object'),
 settlement jsonb NOT NULL CHECK(jsonb_typeof(settlement)='object'),
 expires_at timestamptz NOT NULL CHECK(isfinite(expires_at))
);
CREATE UNIQUE INDEX muse_one_prior ON public.muse_epoch_authorizations ((award->>'prior_state_hash'));
ALTER TABLE public.muse_reigns OWNER TO lab_arena_owner;
ALTER TABLE public.muse_epoch_authorizations OWNER TO lab_arena_owner;
ALTER TABLE public.muse_reigns ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.muse_epoch_authorizations ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.muse_reigns,public.muse_epoch_authorizations FROM
 PUBLIC,anon,authenticated,service_role,lab_arena_service;

-- The signed body, transition and receipt use sorted compact JSON. The contract
-- contains only integers, strings, nulls and booleans at the leaves.
CREATE FUNCTION public.muse_canonical_v1(x jsonb) RETURNS text
LANGUAGE sql IMMUTABLE STRICT SET search_path=pg_catalog AS $json$
 SELECT CASE jsonb_typeof(x)
  WHEN 'object' THEN (SELECT '{'||coalesce(string_agg(to_jsonb(k)::text||':'||public.muse_canonical_v1(v),','
                  ORDER BY k COLLATE "C"),'')||'}' FROM jsonb_each(x) AS a(k,v))
  WHEN 'array' THEN (SELECT '['||coalesce(string_agg(public.muse_canonical_v1(v),',' ORDER BY i),'')||']'
                  FROM jsonb_array_elements(x) WITH ORDINALITY AS a(v,i))
  ELSE x::text END
$json$;
CREATE FUNCTION public.muse_digest_v1(x jsonb) RETURNS text
LANGUAGE sql IMMUTABLE STRICT SET search_path=pg_catalog AS $digest$
 SELECT encode(sha256(convert_to(public.muse_canonical_v1(x),'UTF8')),'hex')
$digest$;

CREATE FUNCTION public.muse_authority_guard_v1() RETURNS trigger
LANGUAGE plpgsql SET search_path=pg_catalog AS $guard$
DECLARE
 a public.muse_round_authority;
 r public.muse_reigns;
 entry public.muse_signed_entries;
 v jsonb;
 prior public.lab_arena_accepted_weight_states;
BEGIN
 IF TG_OP='UPDATE' THEN
  IF OLD.retired_at IS NOT NULL OR NEW.retired_at IS NULL
     OR NEW.retired_at>clock_timestamp() OR to_jsonb(NEW)-'retired_at'<>to_jsonb(OLD)-'retired_at'
  THEN RAISE EXCEPTION 'immutable Muse reign'; END IF;
  RETURN NEW;
 END IF;
 SELECT * INTO STRICT a FROM public.muse_round_authority WHERE round_id=NEW.round_id FOR SHARE;
 IF a.frozen_at IS NULL OR a.frozen_at>clock_timestamp() OR a.stopped_at IS NOT NULL
 THEN RAISE EXCEPTION 'Muse roster not frozen or stopped'; END IF;
 IF TG_TABLE_NAME='muse_reigns' THEN
  r:=NEW;
 ELSE
  SELECT * INTO STRICT r FROM public.muse_reigns WHERE round_id=NEW.round_id FOR SHARE;
 END IF;
 v:=r.winner;
 SELECT * INTO STRICT entry FROM public.muse_signed_entries
  WHERE round_id=r.round_id AND hotkey=v->>'hotkey' AND owner_key=v->>'owner' AND to_jsonb(uid)=v->'uid' FOR SHARE;
 IF r.retired_at IS NOT NULL OR r.release_sha256<>a.release_sha256 OR v->>'round_id' IS DISTINCT FROM a.round_id
    OR entry.original#>>'{terms,release_sha256}' IS DISTINCT FROM a.release_sha256
    OR entry.receipt->>'commitment' IS DISTINCT FROM entry.commitment
    OR entry.receipt->>'release_sha256' IS DISTINCT FROM a.release_sha256
    OR EXISTS(SELECT FROM unnest(ARRAY['score_sha256','confirmation_sha256','evidence_sha256','eligibility_sha256']) f
          WHERE coalesce(v->>f,'') !~ '^[0-9a-f]{64}$' OR v->>f=repeat('0',64))
 THEN RAISE EXCEPTION 'invalid Muse registration or result'; END IF;
 IF TG_TABLE_NAME='muse_reigns' THEN RETURN NEW; END IF;
 SELECT * INTO STRICT prior FROM public.lab_arena_accepted_weight_states
   WHERE network='finney' AND netuid=71 AND epoch=NEW.epoch-1;
 IF NEW.epoch NOT BETWEEN r.first_epoch AND r.end_epoch-1
    OR EXISTS (SELECT FROM public.lab_arena_accepted_weight_states
       WHERE network='finney' AND netuid=71 AND epoch>=NEW.epoch)
    OR NEW.expires_at<=clock_timestamp() OR NEW.expires_at>clock_timestamp()+interval '72 minutes'
    OR NOT NEW.award @> v OR NEW.award->>'schema_version' IS DISTINCT FROM 'leadpoet.muse.award.v1'
    OR NEW.award->'epoch' IS DISTINCT FROM to_jsonb(NEW.epoch)
    OR NEW.award->>'prior_state_hash' IS DISTINCT FROM prior.state_hash
    OR NEW.award->>'genesis_hash' IS DISTINCT FROM prior.state_doc->>'genesis_hash'
    OR NEW.award->>'reviewer_key_hash' IS DISTINCT FROM r.reviewer_key_hash
    OR r.reviewer_key_hash IS NOT DISTINCT FROM prior.state_doc#>>'{signature,public_key_hash}'
    OR coalesce(NEW.award->>'signature_b64','') !~ '^[A-Za-z0-9+/]{80,104}={0,2}$'
    OR NEW.settlement->'epoch' IS DISTINCT FROM to_jsonb(NEW.epoch-1)
    OR NEW.settlement->>'state_hash' IS DISTINCT FROM prior.state_hash
    OR NEW.settlement->'boundary' IS DISTINCT FROM to_jsonb((prior.state_doc->>'valid_until_block')::bigint+1)
    OR NEW.settlement->'ambiguous_recipient_uids' IS DISTINCT FROM '[]'::jsonb
    OR NEW.award->>'settlement_sha256' IS DISTINCT FROM public.muse_digest_v1(NEW.settlement)
    OR NEW.award->>'transition_sha256' IS DISTINCT FROM public.muse_digest_v1(jsonb_build_object(
         'prior_state_hash',prior.state_hash,'previous_epoch',NEW.epoch-1,'matched',true,
         'settlement_sha256',NEW.award->>'settlement_sha256',
         'managed',jsonb_build_array('5Chnr6Y72gdfTFdoZnsCvkndKpMk8jAtt9JAYKaNG3LmU4BW',
          '5FNVgRnrxMibhcBGEAaajGrYjsaCn441a5HuGUBUNnxEBLo9','5GeEtY7Ars1FbSKhueoffzLHrYgw3rxn7eF6egicCbWmNs71')))
 THEN RAISE EXCEPTION 'invalid Muse epoch authority'; END IF;
 RETURN NEW;
END
$guard$;
CREATE TRIGGER muse_reign_guard BEFORE INSERT OR UPDATE ON public.muse_reigns
 FOR EACH ROW EXECUTE FUNCTION public.muse_authority_guard_v1();
CREATE TRIGGER muse_reign_keep BEFORE DELETE ON public.muse_reigns
 FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();
CREATE TRIGGER muse_epoch_guard BEFORE INSERT ON public.muse_epoch_authorizations
 FOR EACH ROW EXECUTE FUNCTION public.muse_authority_guard_v1();
CREATE TRIGGER muse_epoch_keep BEFORE UPDATE OR DELETE ON public.muse_epoch_authorizations
 FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();

-- Read a prospective grant only while active. Never lose the historical
-- evidence of an accepted v2 state, even after a resignation or expiry.
CREATE FUNCTION public.muse_epoch_evidence_v1(p_epoch bigint) RETURNS jsonb
LANGUAGE sql STABLE SECURITY DEFINER SET search_path=pg_catalog AS $evidence$
 SELECT coalesce((SELECT jsonb_build_object('award',g.award,'settlement',g.settlement,
                          'first_epoch',r.first_epoch,'release_sha256',r.release_sha256)
         || CASE WHEN g.award ? 'valuation' THEN '{}'::jsonb ELSE jsonb_build_object('valuation',
              CASE WHEN w.epoch IS NULL THEN c.valuation
                   ELSE coalesce(nullif(w.state_doc#>'{reward_basis,valuation}','null'::jsonb),
                                 w.state_doc#>'{tool_market,valuation}') END) END
   FROM public.muse_epoch_authorizations g JOIN public.muse_reigns r USING(round_id)
   JOIN public.muse_round_authority a USING(round_id)
   LEFT JOIN public.collection_epoch_capacity c ON c.epoch=g.epoch
   LEFT JOIN public.lab_arena_accepted_weight_states w ON w.network='finney' AND w.netuid=71 AND w.epoch=g.epoch
   WHERE g.epoch=p_epoch AND ((w.state_doc->'muse_award'=g.award)
       OR (w.epoch IS NULL AND r.retired_at IS NULL AND a.stopped_at IS NULL AND a.frozen_at IS NOT NULL
           AND a.release_sha256=r.release_sha256 AND g.expires_at>statement_timestamp()))),'{}'::jsonb)
$evidence$;

-- Called only for v2. The existing 721 trigger serializes the original
-- quote set and 771 still enforces the exact tool supplier rules.
CREATE FUNCTION public.muse_publish_guard_v1() RETURNS trigger
LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog SET lock_timeout='2s' AS $publish$
DECLARE
 d jsonb:=NEW.state_doc;
 basis jsonb:=d->'reward_basis';
 award jsonb:=d->'muse_award';
 tools jsonb:=coalesce(d#>'{tool_market,allocations_microusd}','{}');
 capacity public.collection_epoch_capacity;
 r public.muse_reigns;
 g public.muse_epoch_authorizations;
 prior public.lab_arena_accepted_weight_states;
 old public.lab_arena_accepted_weight_states;
 v jsonb;
 debt jsonb;
 protected numeric;
 budget numeric;
BEGIN
 IF NEW.network<>'finney' OR NEW.netuid<>71 OR d->>'schema_version' IS DISTINCT FROM 'leadpoet.arena.accepted_weight_state.v2'
    OR jsonb_typeof(award) IS DISTINCT FROM 'object'
    OR basis->>'schema_version' IS DISTINCT FROM 'leadpoet.collection.fixed_run_quotes.v1'
    OR d - ARRAY['schema_version','network','genesis_hash','netuid','epoch','valid_from_block','valid_until_block',
                 'burn_hotkey','issued_at','reward_basis','tool_market','muse_award','signature','state_hash']<>'{}'
    OR d->>'genesis_hash' IS DISTINCT FROM '2f0555cc76fc2840a25a6ea3b9637146806f1f44b090c175ffde2a7e5ab36c03'
    OR d#>>'{signature,algorithm}' IS DISTINCT FROM 'ECDSA_SHA_256'
    OR coalesce(d#>>'{signature,signature_b64}','') !~ '^[A-Za-z0-9+/]{80,104}={0,2}$'
    OR d->>'state_hash' IS DISTINCT FROM NEW.state_hash
    OR d->'epoch' IS DISTINCT FROM to_jsonb(NEW.epoch) OR d->'netuid' IS DISTINCT FROM '71'
 THEN RAISE EXCEPTION 'invalid Muse envelope'; END IF;
 SELECT * INTO old FROM public.lab_arena_accepted_weight_states
  WHERE network=NEW.network AND netuid=NEW.netuid AND epoch=NEW.epoch;
 IF FOUND THEN
  IF old.state_hash<>NEW.state_hash OR (old.state_doc-'signature') IS DISTINCT FROM (d-'signature')
  THEN RAISE EXCEPTION 'Muse epoch already consumed'; END IF;
  RETURN NEW;
 END IF;
 IF current_setting('transaction_isolation')<>'read committed'
    OR NOT pg_try_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))
    OR NOT pg_try_advisory_xact_lock(hashtextextended('tool_market:emission-issuance',0))
 THEN RAISE EXCEPTION 'Muse requires a current unobstructed claim snapshot'; END IF;
 SELECT * INTO STRICT g FROM public.muse_epoch_authorizations WHERE epoch=NEW.epoch FOR SHARE;
 SELECT * INTO STRICT r FROM public.muse_reigns WHERE round_id=g.round_id FOR SHARE;
 PERFORM 1 FROM public.muse_round_authority
  WHERE round_id=g.round_id AND release_sha256=r.release_sha256 AND frozen_at IS NOT NULL
    AND stopped_at IS NULL FOR SHARE;
 IF NOT FOUND OR r.retired_at IS NOT NULL OR g.award IS DISTINCT FROM award
    OR g.expires_at<=clock_timestamp() OR d->>'network' IS DISTINCT FROM 'finney'
    OR NEW.state_hash IS DISTINCT FROM 'sha256:'||public.muse_digest_v1(d-'signature'-'state_hash')
 THEN RAISE EXCEPTION 'unapproved or expired Muse award'; END IF;

 SELECT * INTO STRICT prior FROM public.lab_arena_accepted_weight_states
  WHERE network='finney' AND netuid=71 AND epoch=NEW.epoch-1;
 SELECT * INTO STRICT capacity FROM public.collection_epoch_capacity ORDER BY epoch DESC LIMIT 1;
 IF capacity.epoch<>NEW.epoch OR capacity.validated_at NOT BETWEEN clock_timestamp()-interval '5 minutes' AND clock_timestamp()
    OR capacity.boundary IS DISTINCT FROM (prior.state_doc->>'valid_until_block')::bigint+1
    OR prior.state_hash IS DISTINCT FROM award->>'prior_state_hash'
    OR prior.state_doc->>'burn_hotkey' IS DISTINCT FROM d->>'burn_hotkey'
    OR prior.state_doc#>>'{signature,public_key_hash}' IS DISTINCT FROM d#>>'{signature,public_key_hash}'
    OR (d->>'issued_at')::timestamptz NOT BETWEEN clock_timestamp()-interval '5 minutes' AND clock_timestamp()+interval '5 seconds'
    OR d->>'issued_at' IS NULL
    OR d->'valid_from_block' IS DISTINCT FROM to_jsonb(capacity.boundary)
    OR d->'valid_until_block' IS DISTINCT FROM to_jsonb(capacity.boundary+359)
    OR award->'valid_from_block' IS DISTINCT FROM d->'valid_from_block'
    OR award->'valid_until_block' IS DISTINCT FROM d->'valid_until_block'
    OR g.settlement->>'block_hash' IS DISTINCT FROM capacity.block_hash
    OR award->>'basis_sha256' IS DISTINCT FROM public.muse_digest_v1(jsonb_build_object(
       'reward_basis',basis,'burn_hotkey',d->'burn_hotkey','tool_market',d->'tool_market'))
    OR (basis-'valuation') IS DISTINCT FROM public.collection_reward_quotes_v1(NEW.epoch)
    OR EXISTS (SELECT FROM public.lab_arena_accepted_weight_states
               WHERE network='finney' AND netuid=71 AND epoch>NEW.epoch)
 THEN RAISE EXCEPTION 'stale Muse issuance or incorrect protected basis'; END IF;
 v:=CASE WHEN basis->>'job_count'<>'0' THEN basis->'valuation'
         WHEN d ? 'tool_market' THEN d#>'{tool_market,valuation}' ELSE award->'valuation' END;
 IF (v-'observed_at') IS DISTINCT FROM (capacity.valuation-'observed_at')
    OR jsonb_typeof(v->'observed_at') IS DISTINCT FROM 'number'
    OR (v->>'observed_at')::bigint NOT BETWEEN extract(epoch FROM clock_timestamp())::bigint-900
                                              AND extract(epoch FROM clock_timestamp())::bigint+5
    OR (v->>'observed_at')::bigint-(v->>'price_updated_at')::bigint NOT BETWEEN 0 AND 900
    OR (NOT award ? 'valuation' AND v IS DISTINCT FROM capacity.valuation)
    OR v->>'block_hash' IS DISTINCT FROM capacity.block_hash
    OR (award ? 'valuation') IS DISTINCT FROM (basis->>'job_count'='0' AND NOT d ? 'tool_market')
    OR (basis->'quotes_microusd') ? (award->>'hotkey') OR tools ? (award->>'hotkey')
    OR d->>'burn_hotkey' IN (award->>'hotkey',award->>'owner')
    OR coalesce(award->>'reserve_microusd','') !~ '^[1-9][0-9]{0,18}$'
    OR coalesce(award->>'amount_microusd','') !~ '^[1-9][0-9]{0,18}$'
    OR jsonb_typeof(award->'reserve_microusd') IS DISTINCT FROM 'number'
    OR jsonb_typeof(award->'amount_microusd') IS DISTINCT FROM 'number'
 THEN RAISE EXCEPTION 'invalid Muse valuation or recipient'; END IF;
 -- Any accrued supplier debt must be covered exactly. A pending supplier
 -- call cannot be assumed to have zero cost.
 SELECT coalesce(jsonb_object_agg(miner,remaining),'{}') INTO debt
   FROM public.tool_market__outstanding_v1(NEW.epoch);
 IF debt IS DISTINCT FROM tools OR EXISTS (
   SELECT FROM public.tool_market_calls c WHERE c.owed_cap_microusd>0
   AND NOT EXISTS (SELECT FROM public.tool_market_call_settlements s WHERE s.call_id=c.call_id))
 THEN RAISE EXCEPTION 'uncovered tool supplier claim'; END IF;
 -- Preserve the governor's signed cutovers and its existing treatment of
 -- uncertain calls. Do not re-add retired historical exposure to every epoch.
 protected:=public.collection_epoch_liability_v1(NEW.epoch);
 IF protected IS NULL OR protected<0 THEN RAISE EXCEPTION 'unknown Muse reserve'; END IF;
 protected:=greatest(1,protected,r.reserve_floor_microusd);
 budget:=(v->>'emission_microusd')::numeric;
 IF (award->>'reserve_microusd')::numeric<protected OR g.expires_at<=clock_timestamp()
    OR (award->>'amount_microusd')::numeric*65535<budget OR budget IS NULL
    OR budget IS DISTINCT FROM (award->>'reserve_microusd')::numeric + (award->>'amount_microusd')::numeric
       + (SELECT coalesce(sum(value::numeric),0) FROM jsonb_each_text(basis->'quotes_microusd'))
       + (SELECT coalesce(sum(value::numeric),0) FROM jsonb_each_text(tools))
 THEN RAISE EXCEPTION 'invalid Muse residual or reserve'; END IF;
 RETURN NEW;
END
$publish$;

ALTER FUNCTION public.muse_canonical_v1(jsonb) OWNER TO lab_arena_owner;
ALTER FUNCTION public.muse_digest_v1(jsonb) OWNER TO lab_arena_owner;
ALTER FUNCTION public.muse_authority_guard_v1() OWNER TO lab_arena_owner;
ALTER FUNCTION public.muse_epoch_evidence_v1(bigint) OWNER TO lab_arena_owner;
ALTER FUNCTION public.muse_publish_guard_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.muse_canonical_v1(jsonb),public.muse_digest_v1(jsonb),
 public.muse_authority_guard_v1(),public.muse_epoch_evidence_v1(bigint),public.muse_publish_guard_v1()
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
GRANT EXECUTE ON FUNCTION public.muse_epoch_evidence_v1(bigint) TO lab_arena_service;

-- Only replace the exact 202 schema check. Do not touch any row, RPC,
-- uniqueness, RLS, quote or supplier trigger. Keep the lock window last.
DO $shape$
BEGIN
 IF NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.lab_arena_accepted_weight_states'::regclass
     AND conname='lab_arena_accepted_weight_states_state_doc_check' AND convalidated
     AND pg_get_constraintdef(oid)=$original$CHECK (((state_doc ->> 'schema_version'::text) = 'leadpoet.arena.accepted_weight_state.v1'::text))$original$)
 THEN RAISE EXCEPTION 'unexpected 202 schema constraint'; END IF;
END
$shape$;
ALTER TABLE public.lab_arena_accepted_weight_states
 DROP CONSTRAINT lab_arena_accepted_weight_states_state_doc_check,
 ADD CONSTRAINT lab_arena_accepted_weight_states_state_doc_check CHECK ((
   ((state_doc->>'schema_version'='leadpoet.arena.accepted_weight_state.v1') AND NOT state_doc ? 'muse_award')
   OR (state_doc->>'schema_version'='leadpoet.arena.accepted_weight_state.v2' AND state_doc ? 'muse_award'
       AND network='finney' AND netuid=71)) IS TRUE) NOT VALID;
CREATE TRIGGER muse_publish_guard BEFORE INSERT ON public.lab_arena_accepted_weight_states
 FOR EACH ROW WHEN (NEW.state_doc ? 'muse_award' OR NEW.state_doc->>'schema_version'='leadpoet.arena.accepted_weight_state.v2')
 EXECUTE FUNCTION public.muse_publish_guard_v1();
DO $restore$
BEGIN
 IF NOT (SELECT had_create FROM pg_temp.muse1275_acl) THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public')
   IS DISTINCT FROM (SELECT nspacl FROM pg_temp.muse1275_acl)
 THEN RAISE EXCEPTION 'public schema authority changed'; END IF;
END
$restore$;
NOTIFY pgrst,'reload schema';
COMMIT;

-- Scanning prior immutable rows uses a separate lock compatible with normal publication.
BEGIN;
SET LOCAL lock_timeout='2s';
SET LOCAL statement_timeout='20s';
ALTER TABLE public.lab_arena_accepted_weight_states
 VALIDATE CONSTRAINT lab_arena_accepted_weight_states_state_doc_check;
COMMIT;
