-- Prepare, but do not activate, one replacement lease for the 16 Mini fragment
-- canary jobs that were proved not-forwarded by the private vault journal.
--
-- 996 remains the study registration and signed-scope authority.  This file
-- only adds an owner-only, immutable proof manifest and an inert admission
-- path.  The retry path is enabled only by an explicit activation call in the
-- same transaction that independently checked the private journal/API export.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

-- These are hashes of the private inputs only.  No prompt, response, key or
-- vault material enters Git.  The journal hash is retained per target so an
-- operator can compare the exact file before activation.
CREATE OR REPLACE FUNCTION arena_ops.mini_fragment_recovery_targets_v1()
RETURNS TABLE(
 batch_id text, slot bigint, scenario_id text, job_sha256 text,
 artifact_sha256 text, request_id text, request_hash text,
 journal_sha256 text, reserved_microusd bigint
)
LANGUAGE sql STABLE SET search_path=pg_catalog AS $targets$
 VALUES
 ('pool-319f53ced020a9feb38e760025c5ed686a967717f9134292ad3fb74bd92e0bdc',0,'MF7-s1','331d6d8e44a6f6a44b275c85e72996322f0ef67711c7a21f7dfef89104f21658','sha256:50b02f160a02b5e3d26778e7124c5bdf2cd4f0b3eeea051ef8596d5bd61ed830','eval-0','680eb1caeb0c061c386032df8ae3e3c4a2403763892d42829badd9eeb0b00f47','fce8bc5db043bca1e3e2bb921e67514dda1b68b416f3b136a2b09bf91d93819b',660),
 ('pool-319f53ced020a9feb38e760025c5ed686a967717f9134292ad3fb74bd92e0bdc',1,'MF7-s2','492104718b288e0c7112f97f04c85403e3b42a6370af23a2c77e522c39e6b72a','sha256:9ceb29858003303dceccb47bbae55e8fc422d23e5cded7c133e61b63d7d461a0','eval-0','f3f877817a4e50025f2500644c4266bf68e14d1f8e6522a428d319ca899ce17d','9d4b1ca2e50f53d7f4b57fbdbb83bde514f7afa27e7c77ebcbca002182001856',660),
  ('pool-40b4d9f63cfd8be3c9b817ff3f889d56738669793fd4be0dadf3dbd9c642750b',0,'MF2-s1','3c36dffc2eaf4e6956a3107620482feaf2f7fe947c70cc2a579a1bd163a016c2','sha256:dca6f84033308b8e4fd41922229039ef2898f036643f9c6d02358062670bd329','eval-0','af44dc2752067e0703413ac044772ee8111e7f18f550ae20342c0350e21990f6','ac63f77ded99068b2aeb15be46f67bd5639a8b31a7fbafe9f9c03392d562b28f',660),
  ('pool-40b4d9f63cfd8be3c9b817ff3f889d56738669793fd4be0dadf3dbd9c642750b',1,'MF2-s2','711902a6253399d58d7d3f96333ac55dc9ac80f651dce7c5336223b36044bc9a','sha256:b8974e436b41f2fe7c71a314354cda78458cd97350549dbbd2757054d6543583','eval-0','b0127a2f4f4f969b18b900549487ee1f4e215590800567c1dc6c6b3a87f89bdd','9b79ff776061d68018f1687eb4aab697d5bf537b4e7f9010c842bee91cb572e0',660),
  ('pool-4558b964bc1b1575c2e744eeb47d4b6b1b4fba74ecb21adc3009302c3fbf9b73',0,'MF1-s1','eb35256571e06397513cc7c3b562ded578d7099006110b02c7a30834dda142f1','sha256:230fb461a5c006ec64480b6f599bfd86849bca4f94e24e777f8bc010a1dc7a5a','eval-0','e1b87a3967875af2740f04c6cf0e611a39b38eabc0e21c8dd954ac615e483c26','8123c5a690b281ef00a1c635bf28f013812ada28007d4e6f0901219840c97977',659),
 ('pool-4558b964bc1b1575c2e744eeb47d4b6b1b4fba74ecb21adc3009302c3fbf9b73',1,'MF1-s2','2cc8e00f37f65307a6d1488a225405c7a0a83fc046ae558ca61ae75ab1ea1d51','sha256:964ef8018e6683ed3e98898f6ac595e111dfb2e577ac2c8178ab4739c429f14c','eval-0','6ed45a9aa2e3e89c807467c0998c6bf726bdbdd2e5c489eef6b3ec9b4e26ad14','3a460c5f423f372cbeb6b76a57846cb260fad8d79fbe34d28776c64beac9b174',659),
  ('pool-61d58a7b280668ea3e9c1faa4a8c420e7f23713b0f3c08376add5950f1d17d22',0,'MF4-s1','1c8204d1dd2ffa6359a8f8fe122ab622fa541d1059c2efc180474fbc3072f7d0','sha256:d1c3eb3ef2db5c7507cdeea0c5d0a565f4bf51999779b5035e5d46c49d7e4739','eval-0','ad00eda853064dea1d0b5226fbaf188c33a75e7bf808d0cc8358908364531311','0a5ef05be74fc18393132cda4b70633f5824904b0879eddafac94c7f6a487fb5',660),
  ('pool-61d58a7b280668ea3e9c1faa4a8c420e7f23713b0f3c08376add5950f1d17d22',1,'MF4-s2','03b848f1534227947d39a4acb25e37d73cdc99f96b4279ed3a84617cb31b3da6','sha256:b4160c43461506c911634b4941037f7f6222bdbc57f78523bd7e7c0fdb9bfa82','eval-0','df2c0f7fb9975ff7e77aabc50f0b642d85168799cd634bdd5ab83c90b92064d8','f1e2bd2baca205fb77cd59904747a164920cc6294c53768ddf43a607f5df9e99',659),
  ('pool-84b067d693785dd0c8d76d95c58086128157c287c15ebc19741231b6d0485df5',0,'MF6-s1','6abe64bd703c2711f7ad12271c50864c91e0bcf94a7e22a3b1d189ca56edb0ac','sha256:acb06f4fc7105f02cc773172732c976aafa7080310f8f71f221d2f85f3d84988','eval-0','137076896ab7d679f5d82dbfb6111073c174949dba28cc59694066add2c3db34','e444799d48bbe42721c23672df42cc8ed8fe59fa05d059450905b41b4d1ac044',660),
  ('pool-84b067d693785dd0c8d76d95c58086128157c287c15ebc19741231b6d0485df5',1,'MF6-s2','053ba2cd736a3f59bded251c4aebcb7b250ec21d69218e3eb201a427b0597edb','sha256:94a82ec0a17a18c3db55c704e94041d74251bbf92a2086fb1ec79aae2a6c8e9b','eval-0','2cd0b26f0ba9a8951a8344fae2a11f1d3019b04dc464d2b5736679892866d5cd','0964701f2b35713f84835bca9373d178087128e24f226e4902ca712afc65868d',660),
  ('pool-89132d7b6914d14ecb00d054776dd8d932f365c21e612bff5572f11026737293',0,'MF8-s1','72cefe173c25963f874d6fbcc540d3e787d7bd7c1ad1ed280e1579841d3dd726','sha256:fc30ee4140f434ec62adffeae777cb39f17f6bd84901f688ecc1bfb619d3b75e','eval-0','b3b79dff9afb7a70811e82a86651b25e5ada06c9f7a39225ac2c2360e97fa348','b18b700617abd05b75afb5754ddce6496a39f849fea7c5e0c03707786bb13a2a',660),
  ('pool-89132d7b6914d14ecb00d054776dd8d932f365c21e612bff5572f11026737293',1,'MF8-s2','4b1d7ce4f303a5b19b8771a2c260c7e12289c7281e5156106d72f224eefef657','sha256:4f0d24f622e6b78dee1571be0fa380ebe61e1809f013fc3881a5440992bd89ec','eval-0','2eba385459f8caf81a4b4c3cd51afe666baf55d0b717bea733c0d5391d276afb','0227d7442750e1f11e5250f0ddbd6bd1f85cf8b0b326b50111564f005b6dea92',659),
  ('pool-b41d42568c87dcc80b554405b42e69a526fe26f80db07b3986c6ab8ac6d8f3c7',0,'MF3-s1','862b047d70f6aa4d95fd34ba2698dcfc3ca053fc9aa5378ed039977c2f70b07a','sha256:7a58791049197402fc7ce00ab8d40f251c4fb3f076ab966f7d2fcf28cbe5de78','eval-0','5292781cf2c85b6f9231bb46427e09384474d0319ea48f4eb9ff9a23c0c6d882','52a6d094be81ae59f26c2e3ef42dfbf901c166cb053b26075018305a15c53a86',660),
  ('pool-b41d42568c87dcc80b554405b42e69a526fe26f80db07b3986c6ab8ac6d8f3c7',1,'MF3-s2','6b7eb1c8bd348f1711618553be8aef88ad40e07eafc7d28aef182951ab1d3a00','sha256:68ea7dd76df4cc843cc7cdb011c5b575c4de467d207f84e017492276d3a87144','eval-0','0396aacd31d24e2c454456f4d0f3511db4b36c450cfdd3a5b47aaef714b65d10','c7e105e7f0c71a2d157304c5ffbb43e587c1c384d4ebdb7701f74901c9ea9302',660),
  ('pool-c97f11eda118320a5ea910b2c411c3cd1d7853a669178296a924f86bd38046ad',0,'MF5-s1','73521d51c053d64d86336941cb6e9b2f4d3ffaa20dd7b661b4a0dce373585852','sha256:853c59227d04aabde87245943f6b48af67827d9ba87a68c8566ed1ae297f2b9a','eval-0','039aa56f35056b8e3f078af32e109f22a38130b993159d0fab776ab03abc6fe1','12c1aa5004f85acc025a2581fdef2741cad31f49eb720801f1afe73a65432496',660),
  ('pool-c97f11eda118320a5ea910b2c411c3cd1d7853a669178296a924f86bd38046ad',1,'MF5-s2','edbeba4bbc303c86e7256d205f33cfc441eaab915c80b2a193cdd459a17f42a0','sha256:24707dab7019551c2c84865fdaa4038d79afe6e6578e142e6ca165d4c6f53fa7','eval-0','eed2c2511140e67d001915bac89c87f37b426dbed4a211999ab750c1a501e6a2','3dcaa30841232a7aa68c4ee4cbdf0c859d899fcdc3787af7d6652e98b6f4b4a6',660);
$targets$;
ALTER FUNCTION arena_ops.mini_fragment_recovery_targets_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.mini_fragment_recovery_targets_v1() FROM PUBLIC;

-- Prevalidate expanded checks while the original constraints and grants still
-- protect the table. Scanning the full job history must not block live claims.
CREATE TEMP TABLE recovery_checks_998 (original name, prior_oid oid, candidate name, candidate_oid oid);
DO $prepare$
DECLARE
 names text[] := ARRAY['collection_jobs_check5','collection_synthetic_key_scope'];
 n text; staged text; prior oid; expr text; exact_slots text; allowed text; installed int;
BEGIN
 SELECT string_agg(format('(batch_id=%L AND slot=%s AND scenario_id=%L)',batch_id,slot,scenario_id),
                   ' OR ' ORDER BY batch_id,slot) INTO exact_slots
 FROM arena_ops.mini_fragment_recovery_targets_v1();
 allowed:=format($allowed$mode='live' AND attempt=2 AND slot IN (0,1)
       AND model='thinkingmachines/inkling-2-mini' AND budget_microusd=1000
       AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000
       AND (price_microusd=0 OR (status='accepted' AND price_microusd BETWEEN 1 AND 1300))
       AND (%s)$allowed$,exact_slots);
 SELECT count(*) INTO installed FROM pg_constraint c
 WHERE conrelid='public.collection_jobs'::regclass AND conname=ANY(names) AND contype='c' AND convalidated
   AND NOT EXISTS (SELECT FROM arena_ops.mini_fragment_recovery_targets_v1() t
                   WHERE strpos(pg_get_expr(c.conbin,c.conrelid),t.batch_id)=0
                      OR strpos(pg_get_expr(c.conbin,c.conrelid),quote_literal(t.scenario_id))=0);
 IF installed=2 THEN RETURN; END IF;
 IF installed<>0 THEN RAISE EXCEPTION 'inconsistent 998 constraints'; END IF;
 FOREACH n IN ARRAY names LOOP
   SELECT oid,pg_get_expr(conbin,conrelid) INTO STRICT prior,expr FROM pg_constraint
    WHERE conrelid='public.collection_jobs'::regclass AND conname=n AND contype='c' AND convalidated;
   IF (n=names[1] AND strpos(expr,'attempt = 1')=0) OR
      (n=names[2] AND EXISTS (SELECT FROM arena_ops.mini_fragment_recovery_targets_v1() t
                              WHERE strpos(expr,t.batch_id)=0))
   THEN RAISE EXCEPTION 'unexpected predecessor in %',n; END IF;
   staged:=n||'_recovery_998';
   -- If a validation was interrupted, recreate only our inactive candidate.
   EXECUTE format('ALTER TABLE public.collection_jobs DROP CONSTRAINT IF EXISTS %I,
     ADD CONSTRAINT %I CHECK ((%s) OR (%s)) NOT VALID',staged,staged,expr,allowed);
   INSERT INTO recovery_checks_998
    SELECT n,prior,staged,oid FROM pg_constraint
     WHERE conrelid='public.collection_jobs'::regclass AND conname=staged;
 END LOOP;
END $prepare$;
COMMIT;

BEGIN;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='180s';
DO $validate$
DECLARE ddl text;
BEGIN
 SELECT string_agg(format('VALIDATE CONSTRAINT %I',candidate),', ') INTO ddl FROM recovery_checks_998;
 IF ddl IS NOT NULL THEN EXECUTE 'ALTER TABLE public.collection_jobs '||ddl; END IF;
END $validate$;
COMMIT;

BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
DO $swap$
DECLARE r record;
BEGIN
 IF EXISTS (SELECT FROM recovery_checks_998) THEN
  LOCK TABLE public.collection_jobs IN ACCESS EXCLUSIVE MODE;
  FOR r IN SELECT * FROM recovery_checks_998 LOOP
   IF (SELECT count(*) FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
        AND (conname,oid) IN ((r.original,r.prior_oid),(r.candidate,r.candidate_oid))
        AND convalidated AND contype='c') <> 2 THEN RAISE EXCEPTION 'constraint changed during validation'; END IF;
   EXECUTE format('ALTER TABLE public.collection_jobs DROP CONSTRAINT %I',r.original);
   EXECUTE format('ALTER TABLE public.collection_jobs RENAME CONSTRAINT %I TO %I',r.candidate,r.original);
  END LOOP;
 END IF;
END $swap$;
DROP TABLE pg_temp.recovery_checks_998;

CREATE TEMP TABLE eval_998_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

CREATE TABLE IF NOT EXISTS public.collection_mini_fragment_recovery_activation (
 singleton boolean PRIMARY KEY CHECK(singleton),
 manifest_sha256 text NOT NULL CHECK(manifest_sha256 ~ '^[0-9a-f]{64}$'),
 journal_checksums_sha256 text NOT NULL CHECK(journal_checksums_sha256 ~ '^[0-9a-f]{64}$'),
 api_proof_sha256 text NOT NULL CHECK(api_proof_sha256 ~ '^[0-9a-f]{64}$'),
 target_digest text NOT NULL CHECK(target_digest ~ '^[a-f0-9]{64}$'),
 target_count integer NOT NULL CHECK(target_count=16),
 activated_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
ALTER TABLE public.collection_mini_fragment_recovery_activation OWNER TO lab_arena_owner;
ALTER TABLE public.collection_mini_fragment_recovery_activation ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.collection_mini_fragment_recovery_activation
 FROM PUBLIC,anon,authenticated,service_role,lab_arena_service;
DO $triggers$
BEGIN
 IF NOT EXISTS (SELECT FROM pg_trigger WHERE tgrelid='public.collection_mini_fragment_recovery_activation'::regclass
                AND tgname='immutable_mini_fragment_recovery_activation') THEN
   CREATE TRIGGER immutable_mini_fragment_recovery_activation
    BEFORE UPDATE OR DELETE ON public.collection_mini_fragment_recovery_activation
    FOR EACH ROW EXECUTE FUNCTION public.lab_arena_append_only_v1();
 END IF;
 IF NOT EXISTS (SELECT FROM pg_trigger WHERE tgrelid='public.collection_mini_fragment_recovery_activation'::regclass
                AND tgname='no_truncate_mini_fragment_recovery_activation') THEN
   CREATE TRIGGER no_truncate_mini_fragment_recovery_activation
    BEFORE TRUNCATE ON public.collection_mini_fragment_recovery_activation
    FOR EACH STATEMENT EXECUTE FUNCTION public.lab_arena_append_only_v1();
 END IF;
END $triggers$;

CREATE OR REPLACE FUNCTION arena_ops.mini_fragment_recovery_digest_v1()
RETURNS text LANGUAGE sql STABLE SET search_path=pg_catalog AS $digest$
 SELECT encode(sha256(convert_to(string_agg(row_to_json(t)::text,E'\n'
   ORDER BY t.batch_id COLLATE "C",t.slot),'UTF8')),'hex')
 FROM arena_ops.mini_fragment_recovery_targets_v1() t
$digest$;
ALTER FUNCTION arena_ops.mini_fragment_recovery_digest_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.mini_fragment_recovery_digest_v1() FROM PUBLIC;

CREATE OR REPLACE FUNCTION arena_ops.mini_fragment_recovery_active_v1()
RETURNS boolean LANGUAGE sql STABLE SET search_path=pg_catalog AS $active$
 SELECT EXISTS (SELECT FROM public.collection_mini_fragment_recovery_activation WHERE singleton
   AND target_digest=arena_ops.mini_fragment_recovery_digest_v1())
$active$;
ALTER FUNCTION arena_ops.mini_fragment_recovery_active_v1() OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.mini_fragment_recovery_active_v1() FROM PUBLIC;

CREATE OR REPLACE FUNCTION arena_ops.mini_fragment_recovery_row_proven_v1(p_batch text,p_slot bigint)
RETURNS boolean LANGUAGE sql STABLE SET search_path=pg_catalog AS $proof$
 SELECT EXISTS (
   SELECT FROM arena_ops.mini_fragment_recovery_targets_v1() t
   JOIN public.collection_jobs j ON (j.batch_id,j.slot)=(t.batch_id,t.slot)
   WHERE t.batch_id=p_batch AND t.slot=p_slot
     AND encode(sha256(convert_to(j.job_id::text,'UTF8')),'hex')=t.job_sha256
     AND j.mode='live' AND j.attempt=1 AND j.status='failed'
     AND j.scenario_id=t.scenario_id AND j.artifact_sha256=t.artifact_sha256
     AND j.model='thinkingmachines/inkling-2-mini' AND j.budget_microusd=1000
     AND j.price_microusd=0 AND j.reward_rate_bps IS NOT DISTINCT FROM 13000
     AND NOT EXISTS (SELECT FROM public.collection_jobs n
                     WHERE (n.batch_id,n.slot)=(j.batch_id,j.slot) AND n.attempt<>1)
     AND NOT EXISTS (SELECT FROM public.collection_vault_dispatches d WHERE d.job_id=j.job_id)
     AND (SELECT count(*)=1 AND count(*) FILTER (
           WHERE c.provider='openrouter' AND c.request_id=t.request_id AND c.key_id=j.openrouter_key_id
             AND c.request_hash=t.request_hash AND c.reserved_microusd=t.reserved_microusd
             AND r.http_status=0 AND r.provider_id IS NULL AND r.cost_microusd=0
            AND r.response_hash='e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855')=1
          FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r USING(job_id,request_id)
          WHERE c.job_id=j.job_id)
 )
$proof$;
ALTER FUNCTION arena_ops.mini_fragment_recovery_row_proven_v1(text,bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.mini_fragment_recovery_row_proven_v1(text,bigint) FROM PUBLIC;

CREATE OR REPLACE FUNCTION arena_ops.mini_fragment_recovery_eligible_v1(p_batch text,p_slot bigint)
RETURNS boolean LANGUAGE sql STABLE SET search_path=pg_catalog AS $eligible$
 SELECT arena_ops.mini_fragment_recovery_active_v1()
    AND arena_ops.mini_fragment_recovery_row_proven_v1(p_batch,p_slot)
$eligible$;
ALTER FUNCTION arena_ops.mini_fragment_recovery_eligible_v1(text,bigint) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.mini_fragment_recovery_eligible_v1(text,bigint) FROM PUBLIC;

CREATE OR REPLACE FUNCTION arena_ops.activate_mini_fragment_recovery_v1(
 p_manifest_sha256 text,p_journal_checksums_sha256 text,p_api_proof_sha256 text)
RETURNS jsonb LANGUAGE plpgsql VOLATILE SET search_path=pg_catalog AS $activate$
DECLARE
 target_count integer;
 proven_count integer;
 existing public.collection_mini_fragment_recovery_activation;
BEGIN
 IF current_setting('transaction_isolation') <> 'read committed' THEN
   RAISE EXCEPTION 'mini fragment recovery requires read committed';
 END IF;
 PERFORM pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
 PERFORM pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));
 IF p_manifest_sha256 IS DISTINCT FROM '116a4fb2ff1128c2dcdf0df7b9b727bf727ee9a2e737f2bd6ea915ebbefff7a0'
    OR p_journal_checksums_sha256 IS DISTINCT FROM 'fe4e3cb739b5ce94bd56453f94b0e704d6a490de283599858b71bcec0ed5c5df'
    OR p_api_proof_sha256 IS DISTINCT FROM 'ec11ba02f52dce10e3a8c247820403594864c93aafc5a6f8f605e533b97b3ad3'
 THEN RAISE EXCEPTION 'mini fragment recovery proof digest mismatch'; END IF;
 SELECT * INTO existing FROM public.collection_mini_fragment_recovery_activation
  WHERE singleton FOR UPDATE;
 IF FOUND THEN
   IF existing.target_digest IS DISTINCT FROM arena_ops.mini_fragment_recovery_digest_v1()
      OR (existing.manifest_sha256,existing.journal_checksums_sha256,existing.api_proof_sha256)
      IS DISTINCT FROM (p_manifest_sha256,p_journal_checksums_sha256,p_api_proof_sha256)
   THEN RAISE EXCEPTION 'mini fragment recovery already activated with different proof'; END IF;
   RETURN jsonb_build_object('status','existing','target_count',existing.target_count);
 END IF;
 IF (SELECT count(*) FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
      AND conname IN ('collection_jobs_check5','collection_synthetic_key_scope') AND convalidated)<>2
 THEN RAISE EXCEPTION 'mini fragment constraints not validated'; END IF;
 SELECT count(*) INTO target_count FROM arena_ops.mini_fragment_recovery_targets_v1();
 IF target_count <> 16 THEN RAISE EXCEPTION 'mini fragment target manifest changed'; END IF;
 SELECT count(*) INTO proven_count
 FROM arena_ops.mini_fragment_recovery_targets_v1() t
 WHERE arena_ops.mini_fragment_recovery_row_proven_v1(t.batch_id,t.slot)
   AND EXISTS (SELECT FROM public.collection_selected_slots s WHERE (s.batch_id,s.slot)=(t.batch_id,t.slot));
 IF proven_count <> target_count THEN
   RAISE EXCEPTION 'mini fragment SQL evidence is incomplete: % of %',proven_count,target_count;
 END IF;
 INSERT INTO public.collection_mini_fragment_recovery_activation
   (singleton,manifest_sha256,journal_checksums_sha256,api_proof_sha256,target_digest,target_count)
 VALUES (true,p_manifest_sha256,p_journal_checksums_sha256,p_api_proof_sha256,arena_ops.mini_fragment_recovery_digest_v1(),target_count);
 RETURN jsonb_build_object('status','activated','target_count',target_count,
                           'manifest_sha256',p_manifest_sha256,
                           'journal_checksums_sha256',p_journal_checksums_sha256,
                           'api_proof_sha256',p_api_proof_sha256);
END
$activate$;
ALTER FUNCTION arena_ops.activate_mini_fragment_recovery_v1(text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION arena_ops.activate_mini_fragment_recovery_v1(text,text,text) FROM PUBLIC;

DO $install$
DECLARE
 item record; body text; attrs jsonb; patch text; predicate text; target_batches text;
 claim constant regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 gate constant regprocedure:='public.collection_evaluation_release_v1(text)'::regprocedure;
BEGIN
 SELECT '('||string_agg(DISTINCT quote_literal(batch_id),',' ORDER BY quote_literal(batch_id))||')'
 INTO target_batches FROM arena_ops.mini_fragment_recovery_targets_v1();
 IF (SELECT count(DISTINCT (batch_id,slot)) FROM arena_ops.mini_fragment_recovery_targets_v1()
     WHERE slot IN (0,1))<>16 OR
    (SELECT count(DISTINCT batch_id) FROM arena_ops.mini_fragment_recovery_targets_v1())<>8
 THEN RAISE EXCEPTION 'unexpected mini fragment target manifest'; END IF;
 IF EXISTS(SELECT FROM public.collection_mini_fragment_recovery_activation) AND
    NOT arena_ops.mini_fragment_recovery_active_v1() THEN RAISE EXCEPTION 'active target digest changed'; END IF;
 FOR item IN SELECT * FROM (VALUES
   (gate, 'j', 'WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)'),
   ('public.collection_held_evaluation_draws_v1()'::regprocedure, 'j', 'WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)'),
   ('public.collection_hint_slots_v1()'::regprocedure, 'pending', '), candidates AS MATERIALIZED ('),
   ('public.collection_hint_slots_v1()'::regprocedure, 'j', 'AND NOT EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot)'),
   ('public.collection_evaluation_canary_complete_v1(text)'::regprocedure, 'canary', 'ON j.batch_id=p_batch AND j.slot=s.slot'),
   ('public.collection_pool_pack_state_v1(text,integer)'::regprocedure, 'collection_jobs', 'FROM public.collection_jobs WHERE batch_id=p_batch'),
   (claim, 'taken', 'WHERE taken.batch_id=s.batch_id AND taken.slot=s.slot'),
   (claim, 'j', 'WHERE (j.batch_id,j.slot)=(front.batch_id,front.slot)'),
   (claim, 'claimed', 'WHERE claimed.batch_id=p_batch AND claimed.slot=candidate.slot'),
   (claim, 'issue', 'INSERT INTO public.collection_jobs(job_id,batch_id,mode,registration_id'),
   ('public.collection_evaluation_job_guard_v1()'::regprocedure, 'guard', 'NEW.attempt IS DISTINCT FROM 1')
 ) AS edits(fn,kind,marker) LOOP
   SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
   FROM pg_proc p WHERE p.oid=item.fn AND p.proowner='lab_arena_owner'::regrole;
   IF item.kind='canary' THEN
     -- A failed first lease is never a success. Require the two accepted
     -- second leases and all of the usual artifact, terms and billing checks.
     patch:=format($canary$%s
    AND CASE WHEN p_batch IN %s AND arena_ops.mini_fragment_recovery_active_v1()
      THEN j.attempt=2 AND j.status='accepted' ELSE true END$canary$,item.marker,target_batches);
   ELSIF item.kind='pending' THEN
     -- Preserve 978's indexed anti-join. Add only the selected recoveries
     -- to the candidate set, then use the same eligibility check below.
     patch:=format($pending$  UNION ALL
   SELECT s.batch_id,s.slot FROM public.collection_selected_slots s
   WHERE s.batch_id IN %s AND s.slot IN (0,1)
     AND arena_ops.mini_fragment_recovery_eligible_v1(s.batch_id,s.slot)
 %s$pending$,target_batches,item.marker);
   ELSIF item.kind='issue' THEN
     patch:=format($issue$IF p_batch IN %1$s AND n IN (0,1)
       AND arena_ops.mini_fragment_recovery_eligible_v1(p_batch,n) THEN
   attempt_number:=2;
 END IF;
 %2$s$issue$,target_batches,item.marker);
   ELSIF item.kind='guard' THEN
     patch:=format('(%2$s AND (NEW.batch_id IN %1$s AND NEW.slot IN (0,1) AND NEW.attempt=2 AND arena_ops.mini_fragment_recovery_eligible_v1(NEW.batch_id,NEW.slot)) IS NOT TRUE)',target_batches,item.marker);
   ELSE
     predicate:=format($test$CASE WHEN %2$I.batch_id IN %1$s AND %2$I.slot IN (0,1)
       AND %2$I.attempt=1 AND %2$I.status='failed'
       THEN NOT arena_ops.mini_fragment_recovery_eligible_v1(%2$I.batch_id,%2$I.slot)
       ELSE true END$test$,target_batches,item.kind);
     patch:=item.marker||' AND '||predicate;
   END IF;
   IF strpos(body,patch)>0 THEN CONTINUE; END IF;
   IF cardinality(string_to_array(body,item.marker))<>2
   THEN RAISE EXCEPTION 'unexpected 998 predecessor in %',item.fn; END IF;
   EXECUTE replace(body,item.marker,patch);
   IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=item.fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION '998 function privileges changed'; END IF;
 END LOOP;

END $install$;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_998_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
