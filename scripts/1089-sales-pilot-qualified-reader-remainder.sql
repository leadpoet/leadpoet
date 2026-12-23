-- Independent opening review SHA-256 e0a87f8935162fd3264266af31dee10e0a98f4f7f66a765bbe980b4f609b0171
-- Sales 1000 pilot reader remainders only after four signed replies.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  batches constant text[] := ARRAY['pool-1093d7b42572456f80f0b2bc1850805a0d91524734803986906ad18799a2da1a','pool-5f0b075458e21755dde880ff0ea18509cbe22aae1d07e6179006311849b79d13'] ;
  prior_batches constant text[] := ARRAY['pool-f7f7b893cf545a9c82d78f23aa4711377e78ee3e1b72885bdde5439c31a4b2b1', 'pool-b3e7f9de0feeda57f7e6fdfd5a6e8144baef746e3e3f0105e845066d52c02d8e'];
  prior_scopes constant text[] := ARRAY['200099aca2c6940db4d0f08ca3920e5f33254f5ed8d5ce6b65c00da68328ae64', '0eb14965fb1ee6e3bf12420681d762d197ec319255c4a3d5b29d6eb55c635bc0', '267f68fdbea0092894d0847f13655ca1c97db7fdf7df243fb893b40fd5d35b70', '76b18e46cc54998ebe47d8346647fc0b55c4087fe27593614d17df7e41c61847', '93e6ff7bde771bf2dd10a4240dfbb53d63f9d3279c18fe05617d5a4f62b095af', '7097e6cb862be565369bdfaf1c2cfa30c28c990dfabc3042183294380aa19c62', 'c1e2db5d8b9a61e85d97ec1b75414e0c5d0f853947007c020437d3211df91660', '30bbf3550ef14c6184ca6e4984ce8ccac359320af3fcb926d7b61453a1fd15bb', 'de4118d98b15dbd04efb17e44ea3410d1cdf65b5273d58cd4cdcc172d0640cb8', 'fb4032b4e210f9cfa36f8fdd8d9096f30cc552d6a06e817c7c54de10dc1b0ccb', 'f14c273a8e0bccbd6ff6166e251e6013b2fd5cd063e7454286c4262953288651', '810aa2b20c18c8d955c09f77a427bae29e08b2ab3003d5f3901e9bfb8ad0c022', 'f961d916c781b0d4580339685197302ac0bbe2f44281cc52334053fd83fdc581', '200407f7062fea777880b35c7485c489b28d58f7e3aa7ea54f0b5b9d2eb75f45', '49203cea8e4cad0e4512e1b1b7becf30fe1a9139b26d73197094ba29e1f3d241', '873aa7cc2759605139dd802d246d39b7289fdd51d6d2ae23b42c5a63a4ef3b55', '4d67cf10033326b544c5389d2d17b0783d0d0f24fce17fe21e7d162a15f33a50', 'd8fb1bb91c050f22f22705f10398eeea7c7ef871ebae0b92a1199fb912d307bb', '9271ecdcb62ef1ac4069af9fb8f3a22cc8887ecc98799930f7e08a7f756cae6a', '89e338fcb4c51f5c085afcac99f1c181b4c32f2a5a8b124be122f903d37d4b6c', 'b83beb0893cfe4134d72e45fd701c064ee92c48b02459cb871db3491419f0978', '36c62c1f196eebd088e65fb0503788b36fb6f86d9475f6d3de01d08e7c7afb98', 'e39650c42840abe698131a683b7428fc6d364cbe00f6fbe784d37ddcff2e4167', '15f6799744374a4131bd5b88f2729ee67c770921b2e5673584553f915005848d', 'ef26db1eb43670bf01b6234e3a4b3a11a3f90924cc7a488eae3b5299b1827413', 'd6b30c56f0de549f23590fc0477b699052db40e59fb45ba897017d691b2c0b35', '4f9f3aaa1ad5d931801bcc272382ab1fe516569543156b4e83f98c14463915b7', 'b307d0517e3d6eaac03476a3e72b8afd872dbf2ff8424779ceaf91121768180b'];
  scopes text[]; signed_hashes text[];
  prior constant text[] := ARRAY[
    '1277edd1fbc7c0f59afd1b7c42e21117eddc118573df1713e5e4a6dcfd70e180',
    '37c3959d83e4cadb28993527c1ed35e704206601409f14412de855549c6c18fb']::text[];
  targets constant text[] := ARRAY[
    '22913c0709fc9550cb3a183c3c0c5da72625f6534afaf9cee4daf86940a1ad20',
    '2bab9590a8528c8f75331b418293be449f04f758f0b022be0e4c5137910e8c80',
    '369efb2ac3a283f1fa32faca1192d958b23ecf0eac9db03cc31d7e073410ac75',
    '3ed963c9b8e6e8541bd97fdce4d5731248d7b79f4050dcaa7bc01828cab5d2b3',
    '436a1489dd47c70c406964014fb1e92894dae9f7c297efce10b4b94ca6df263c',
    '45edf54acca2d708cdd65c2570062fa59054c9ce7f52dbce3dfb2e78bdbc8bc2',
    '48e3797981e5312fc3932ad61e9283da3d122d98b43b12c9caeb0bc5344377db',
    '5e12d04df1e03c9dc03ac9cbcefc1e3c2fdc19c5e99d4c5356df78150469dc27',
    '6672603deaba462f3f9ba1451f6384ce9ac5b5f1c1eb4cc7b89e8e1925ee9188',
    '6773c164e9a697f814c6163d97e6070f1992a229c0ee120d30c8a9921e230b82',
    '774a939b9cf743fb71732cd0dfd911815cb8b94d62b0a53d4e95be85bf70f170',
    '7f14c76f6d5bf8bf8dd9b896674e40140fee486336764f7014e770d5a4fc794d',
    '8fc5025adab9c097b56216a90e1c1d9624b2667abbd5d8950ba449cacc079ecb',
    '96313a6cad50630c26264b74a805d953ece8cf321f4962dd85af8d277a185f3b',
    '9ed5c915e78a7c0062c12407ee7147f9150f9847156ae4c075733b1d870278cb',
    'b15aeb65d3846c4fad8f0eb35f0d531282818bf9473238b8568bf3436af3b83a',
    'b5fed58047cd47a70350945228a037f222d6c2ef9da0e1f663caa130c04325f2',
    'ba1f67fa45e165e917c8c6f6867e147aa5780c6f1ea058c91ae8948305d78fe6',
    'bbd91d0696c9fa1c81253f51dd29ab0c63ec7a561e27e75d53e69c58f27ee19c',
    'e0b8a87dee688125773553f24657e57fc7b147f459a80c8bfd8a143f15aca4ad',
    'e3aa80dc109803ee8f059faa013e9df1a99d3d4999433c07026f4f9fe270ccc5',
    'e9f17107e817684a2e7ccbceb161af384fb82170c755774f0ac1c51e1925f8a5',
    'ea35b954c306f5dde63d4bc58156c4d9007d0e0be49047e99870ae5099dc0514',
    'f32c7d66e5884ca1791b92629902857d0df704b1920adcc1e655349c87946501',
    'fbc16fb23a03233b35cbffab66fb822ec35fdde5f8f08c2651be7fcaf2e7037a',
    'fc94312d317b0227c7bf672e263b4235dd106d58f4bb11540ea4b14af039dbc6']::text[];
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C") INTO scopes FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(ARRAY['37c3959d83e4cadb28993527c1ed35e704206601409f14412de855549c6c18fb','e3aa80dc109803ee8f059faa013e9df1a99d3d4999433c07026f4f9fe270ccc5','b15aeb65d3846c4fad8f0eb35f0d531282818bf9473238b8568bf3436af3b83a','2bab9590a8528c8f75331b418293be449f04f758f0b022be0e4c5137910e8c80','fbc16fb23a03233b35cbffab66fb822ec35fdde5f8f08c2651be7fcaf2e7037a','9ed5c915e78a7c0062c12407ee7147f9150f9847156ae4c075733b1d870278cb','8fc5025adab9c097b56216a90e1c1d9624b2667abbd5d8950ba449cacc079ecb','369efb2ac3a283f1fa32faca1192d958b23ecf0eac9db03cc31d7e073410ac75','e0b8a87dee688125773553f24657e57fc7b147f459a80c8bfd8a143f15aca4ad','7f14c76f6d5bf8bf8dd9b896674e40140fee486336764f7014e770d5a4fc794d','48e3797981e5312fc3932ad61e9283da3d122d98b43b12c9caeb0bc5344377db','6672603deaba462f3f9ba1451f6384ce9ac5b5f1c1eb4cc7b89e8e1925ee9188','5e12d04df1e03c9dc03ac9cbcefc1e3c2fdc19c5e99d4c5356df78150469dc27','e9f17107e817684a2e7ccbceb161af384fb82170c755774f0ac1c51e1925f8a5','1277edd1fbc7c0f59afd1b7c42e21117eddc118573df1713e5e4a6dcfd70e180','22913c0709fc9550cb3a183c3c0c5da72625f6534afaf9cee4daf86940a1ad20','bbd91d0696c9fa1c81253f51dd29ab0c63ec7a561e27e75d53e69c58f27ee19c','b5fed58047cd47a70350945228a037f222d6c2ef9da0e1f663caa130c04325f2','436a1489dd47c70c406964014fb1e92894dae9f7c297efce10b4b94ca6df263c','ba1f67fa45e165e917c8c6f6867e147aa5780c6f1ea058c91ae8948305d78fe6','774a939b9cf743fb71732cd0dfd911815cb8b94d62b0a53d4e95be85bf70f170','fc94312d317b0227c7bf672e263b4235dd106d58f4bb11540ea4b14af039dbc6','f32c7d66e5884ca1791b92629902857d0df704b1920adcc1e655349c87946501','6773c164e9a697f814c6163d97e6070f1992a229c0ee120d30c8a9921e230b82','45edf54acca2d708cdd65c2570062fa59054c9ce7f52dbce3dfb2e78bdbc8bc2','ea35b954c306f5dde63d4bc58156c4d9007d0e0be49047e99870ae5099dc0514','96313a6cad50630c26264b74a805d953ece8cf321f4962dd85af8d277a185f3b','3ed963c9b8e6e8541bd97fdce4d5731248d7b79f4050dcaa7bc01828cab5d2b3']);
  PERFORM 1 FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes || prior_scopes)
    ORDER BY scope_sha256 FOR UPDATE;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior_scopes) AND NOT enabled)<>28
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(prior_batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(prior_batches))
     OR EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(prior_scopes))
  THEN RAISE EXCEPTION 'Prior writing panel is no longer untouched and held'; END IF;
  IF cardinality(scopes) IS DISTINCT FROM 28
    OR encode(sha256(convert_to(array_to_string(scopes,''),'UTF8')),'hex')
       IS DISTINCT FROM '70dd151438a992e9ee0b73f5d9be29a0563fa8258cea0c96fbdf9a52a496617b'
    OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(batches))<>4
    OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(batches))<>4
    OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(batches))<>4
    OR (SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C") FROM arena_ops.priority_audit
         WHERE scope_sha256=ANY(scopes) AND applied) IS DISTINCT FROM prior
    OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior) AND enabled)<>2
    OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes) AND enabled
               AND NOT scope_sha256=ANY(prior||targets))
  THEN RAISE EXCEPTION 'Sales supplemental opening scope drift'; END IF;

  SELECT array_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') ORDER BY j.scenario_id) INTO signed_hashes
 FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id)
 JOIN public.collection_call_receipts r USING(job_id,request_id)
 JOIN public.collection_calls c USING(job_id,request_id)
 WHERE j.batch_id=ANY(batches) AND j.slot IN (0,1) AND j.attempt=1 AND j.finished_at IS NOT NULL
 AND d.request_id='eval-0' AND r.http_status=200 AND r.cost_microusd>0 AND r.cost_microusd<=c.reserved_microusd
 AND public.collection_verified_generator_bill_v1(j.job_id)=jsonb_build_object('calls',1,'cost_microusd',r.cost_microusd)
 AND j.status='accepted' AND j.artifact_sha256 IS NOT NULL;
  IF signed_hashes IS DISTINCT FROM ARRAY[
    'b4edef2143c21e6e8871dbd47ef3d4172508a6b764146a09d4115890f7d8a6c3', '0164fa6a3da29dc94d3a6375bd3aac2f6770bf55a3df741bd221f2336cce1a21', 'a03b5b77e32e63b78fd1757b1a143c93ef1bcc07d731349c0b5b2f5ad25874ab', '6c2ef6c1fd8c31b1858974cec0245c34f98945c149b05e70124e16e000376797']::text[]
  THEN RAISE EXCEPTION 'Sales supplemental signed opening evidence differs'; END IF;
  IF EXISTS (SELECT FROM unnest(batches) AS t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
    OR (SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))<>2
    OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets) AND enabled) NOT IN (0,26)
    OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(targets)
        AND slot_count=20 AND purpose LIKE 'Primary panel #227 writing %'
        AND (scope_sha256,max_spend_microusd) IN (VALUES
      ('e3aa80dc109803ee8f059faa013e9df1a99d3d4999433c07026f4f9fe270ccc5',920000),
      ('b15aeb65d3846c4fad8f0eb35f0d531282818bf9473238b8568bf3436af3b83a',920000),
      ('2bab9590a8528c8f75331b418293be449f04f758f0b022be0e4c5137910e8c80',920000),
      ('fbc16fb23a03233b35cbffab66fb822ec35fdde5f8f08c2651be7fcaf2e7037a',920000),
      ('9ed5c915e78a7c0062c12407ee7147f9150f9847156ae4c075733b1d870278cb',920000),
      ('8fc5025adab9c097b56216a90e1c1d9624b2667abbd5d8950ba449cacc079ecb',920000),
      ('369efb2ac3a283f1fa32faca1192d958b23ecf0eac9db03cc31d7e073410ac75',920000),
      ('e0b8a87dee688125773553f24657e57fc7b147f459a80c8bfd8a143f15aca4ad',920000),
      ('7f14c76f6d5bf8bf8dd9b896674e40140fee486336764f7014e770d5a4fc794d',920000),
      ('48e3797981e5312fc3932ad61e9283da3d122d98b43b12c9caeb0bc5344377db',920000),
      ('6672603deaba462f3f9ba1451f6384ce9ac5b5f1c1eb4cc7b89e8e1925ee9188',920000),
      ('5e12d04df1e03c9dc03ac9cbcefc1e3c2fdc19c5e99d4c5356df78150469dc27',920000),
      ('e9f17107e817684a2e7ccbceb161af384fb82170c755774f0ac1c51e1925f8a5',920000),
      ('22913c0709fc9550cb3a183c3c0c5da72625f6534afaf9cee4daf86940a1ad20',540000),
      ('bbd91d0696c9fa1c81253f51dd29ab0c63ec7a561e27e75d53e69c58f27ee19c',540000),
      ('b5fed58047cd47a70350945228a037f222d6c2ef9da0e1f663caa130c04325f2',540000),
      ('436a1489dd47c70c406964014fb1e92894dae9f7c297efce10b4b94ca6df263c',540000),
      ('ba1f67fa45e165e917c8c6f6867e147aa5780c6f1ea058c91ae8948305d78fe6',540000),
      ('774a939b9cf743fb71732cd0dfd911815cb8b94d62b0a53d4e95be85bf70f170',540000),
      ('fc94312d317b0227c7bf672e263b4235dd106d58f4bb11540ea4b14af039dbc6',540000),
      ('f32c7d66e5884ca1791b92629902857d0df704b1920adcc1e655349c87946501',540000),
      ('6773c164e9a697f814c6163d97e6070f1992a229c0ee120d30c8a9921e230b82',540000),
      ('45edf54acca2d708cdd65c2570062fa59054c9ce7f52dbce3dfb2e78bdbc8bc2',540000),
      ('ea35b954c306f5dde63d4bc58156c4d9007d0e0be49047e99870ae5099dc0514',540000),
      ('96313a6cad50630c26264b74a805d953ece8cf321f4962dd85af8d277a185f3b',540000),
      ('3ed963c9b8e6e8541bd97fdce4d5731248d7b79f4050dcaa7bc01828cab5d2b3',540000)))<>26
  THEN RAISE EXCEPTION 'Sales panel remainder scope or canary mismatch'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(targets) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes) AND enabled)<>28
  THEN RAISE EXCEPTION 'Sales panel incomplete'; END IF;
END $release$;
COMMIT;
