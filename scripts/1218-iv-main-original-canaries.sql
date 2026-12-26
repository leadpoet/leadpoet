-- Poet 878, only the two original openings in each main batch IV006 through IV095.
-- Signed native export a9ad87ed29e37b319dc702cc3cdb6382bf2151c260562d5379a8b8d22f46b862
-- Only previously unselected original main windows. No resends or automatic selection.
-- Review 9ca7099f0f40e5a68472086369d5e1842aa32978d938a94d459e1870da8b6c19
-- Intake dd6d4ba6638bf847f110792d21fd9dac990f5f2289d8362869fcf9816d5cf7de
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $release$
DECLARE
  label constant text := 'Muse IV (glimmer-intervention-value-2026-12-26) ';
  source_commit constant text := '731a9d485c0f502b1b29486a75d3924be5fcf7db';
  opening constant text := 'b437f67c7633467acfc88f722bafbde4109f7fc164136a3f1d0ee56c4f3498c7';
  model_id constant text := 'meta/muse-glimmer-1.5';
  caps constant jsonb := jsonb_build_object(model_id,22500);
  prior_scopes constant text[] := ARRAY[
    'b437f67c7633467acfc88f722bafbde4109f7fc164136a3f1d0ee56c4f3498c7',
    'b9ac62d61d02e613e7ed000b51fe825723b923da447f56ed90dd80951341d838',
    'be4931c66a58f97cf0a14f4d8a10b8b57d3a98d0f417cc92370ca68265a4973c',
    'd8429b1df19bb777fbb8a19ce39f92dd048685ce237e26e7b0f852e99a708114',
    'b10d752ca921d5e4ad3b27d3b4d3a1e0144af535fcb467e5291d0ec458288485',
    '5f64c505d91c0c2c9827e1e51f23546a598b9561f60766393ad51f406be53456',
    '0c9c09ba38b5fc86a4e18c7e7704e93a92e1e38b03e8eb7f043cb43db92b688d',
    '96dca71f893675e58b4220b210f6f9ca4dbf7fdfa78fb0c74c04782056ea040e',
    '989eb054fc52538e6cb3ed65485df36071181c404a680577589402fe904cec7d',
    'c3214fb49dc81beefd8500ef654c4c076ae19dbc92cca67b259bf3ddd7544a15',
    'b678e50b14029962bb160d4c91f6e8973f641ef496d1c94ba6895265467f1c5c',
    '7d61335812b87a844616950e3f25d979f86f0c0b8ebf3a33d5b32942e22a1f1f'];
  next_scopes constant text[] := ARRAY[
    '9c5bbd44cd5b39a30ced3bf7a004290ea5a8c153ce017415865fc361d2bd1ab0',
    '38961ff17c6a9f8f90bab7716cf203502e24817372052eb87c9cb9395379f760',
    '0652288189d21c8452605370c018a589e4316c5c650af1287b9db59d48c59fd2',
    '40ca38e4aa58d11b55ebe79cd5b5b1ad1acb5265ad2a454d6ce5d24a2ffdafbc',
    'eb6c1080a799868479351dcd372b049e0b7e592ab4e7e7449910ff84e9a78fdb',
    '7b809aafe505544ea1c13f395acf9278ea2dfa0bb1b73700c10958d817c58fd5',
    'ce0875520cf4e2e9378a168516e2b232dfacd1b728106caa8b6cc4a87653f927',
    'a2955bb8d61df5acc8a94410816fd1db18e9b7b548c7852eff9fe3aa60dc97d4',
    '4277be5daee99f107b91703bd5c29366a453c92b842862f83c3cec7ff06698e6',
    'da417f445a183f99883ab56fca0a6b584894cba59ccb86c2eb2b30c04ef2a08b',
    'e69058ff3b0f15d2e03843ac2f6fd1e3415545e56ee43e567fe9ca817f402fdd',
    'c077718c97268a3c357f7f8087c2489642672610b2d339ac92ff26870436d00a',
    'c2694aa2d809f2cfc531d4b699b545be363055e06d90e46fa9e69bc09fe45e66',
    '94142f4249c4b4c1be47e20c8957b65353e73c6046f56fb24a97aaace7e63616',
    '8e2cb099199627cc85be4545ba65a08fa2716752bc540ebc9092724e3b637f17',
    '6093e59bbd8bb85dd7e36f9ef19c74a5befa5479147095bc53c7a71e969c7427',
    'f41a4f2f4dbde7598bc7469b4da05cf13fd61489b955d5b5d56c734b5a7d1ac6',
    '22b537be5955a067ac629885532493eff6547159b42db797d979bc303f5473f0',
    '6499424bf68b5bf1de2ac846aae65467f3a419ca7fe86148e02cbe469d67cc5b',
    'b8293cfd4d1c45a8847d889387542fe1bbdacd90daf9447b7db80d6448f7bd3e',
    'ac9b87cfa4993d4aa48e334369eae8b1848ec40e044c3971570a3efad42bc270',
    '7c7f83d9c268bb3271a5bc444d552b574748d0630d6813535aa26094b861645f',
    '541e6e26374565236d522f6b50ae78925d62e1505660c2571c9fd9bb13b9e8e7',
    '83e43d111ba68daf357fd5b279b432220241bef5042281ee576d4e894e7dbb54',
    '26ac8fcc531f21e9c5f4bd4a0c32767e908229d9d283cd59eac3977756b929a0',
    '2fff61b7b395ebd015eb22e424761db41f215939e656107030819cce28db8238',
    'b433ed8ca9143b2092572698df8a21b2d16670e59bb86ec5cc685f077b90be35',
    '0389f41d633d05ad88876e26d3cb285174a63299593acf9c6b9e54be7ee96d98',
    '1161a530d87cf60337f410375caae51b58b551981c41ae42d7e3c4b843254d80',
    'b80dbf1af97c031ea37f4cfa76ebadad228542ce0657ab4579e71b1ff785ecd6',
    '8b6a4ac7c768eb7ec7a37711c43dfaacfc224c65bc033e01a7bfe4f3acd5ca55',
    'e6542d15ade2302e1505a59366b6f70c2059daaf3ea512c1ce3036c006389253',
    'dbb5780b0db9b4210ffc65b488b7e0e89958c5b1b8c8c558ab2f582a845c9073',
    '7f26764fb748f66149f92f9dad0f65a0c04b40a5101a9a63c6becd21939967b7',
    '45a413d20b85e6d4e87d65d4f985803916947620b1f97bb17b21711508607e49',
    '9e307edbe2b0150c28a83aa33828753d272beb0e2f4be30feddc6d9ec6cc08ab',
    'a796470c43c324d9a2a1e794aef95e69139011c30684d792cbaed68efbaa0de1',
    '1f7be98cd23da63dcc8dfd2bb1cb94729f58c8ce1e3cf232d8b87024cce39b47',
    'e31038d0f90d00e26fb3c15495dfab9dc1ad34e58cbe31ad678bf93b64a6e543',
    '43830d31ffe48aea66b921c8b0009d3fa41d1f96bf534c9f5745cd4805ee2b14',
    '3703a3e3e06ca7789fce5a6f2482ceb76ffb5ee8bd3d840b589d218f53dbb6ab',
    'c7244f7fb14f590f9bf67b97b091a6901ebf768c1a2f1d315409507a0e1ab761',
    '3a0159375c236a012991e5d75d1752235e443936cde044019e88b90252ee6147',
    '985d06e7d0561b9a38c7cd06f99d5434f305b0d23bc29d34565b256f6b366b90',
    '74fd765c14d044882aaa0eea548106038686c854d52e0c219e46740428f86356',
    'f13ab7565aa7031cff4a053bb6ede3422e2edffff74daba9ee1a2cf64ff80a6d',
    'cbd02c538459441ca5a1365a8dfff2321882d612e9ecf3e61439e79d16614510',
    '0bb03fd8c0ac80917a04abac6389ff090cb7b41712f694c501ad832e37c33aa8',
    '2075ae4b79436b0f563bdc8a8d5512cae33dcd8386399bc7e0f87e6b9478f520',
    'ea5d16b0d41db345c14935d981f2175aabfda6b81976a67031acb927da30ab4e',
    '1a53a3ccdd0a3f96114e7db0f1a8a5ebfd82c6f52b787239bca59e069cd86777',
    '43e8f90a7c5b0342832ffe5b164b9377758beac93581719d2bdc488732ab8d2b',
    '47c746b5f5b197113421f4916d250d6edb38a3658c3bb06e0195b5b6acf0adfb',
    'd2333587a859acfeb5b72f4554f5cc50789d5ed13ca0dd643ad8a9cd9e23e2a8',
    '4339bcc3aecfb5f2540c6d80ab1dfa2283916d11e7c4aa770c48a33657cd32ad',
    '9113834f4e15610c6738a30b959ae5a5b7ef966372fdde724361f73335a9ffe6',
    '9003efe94004b27ff059aef7324db9893de90841216f43a159a2901e959e9d97',
    'ac252456dca9b6aacf7e769d1aaae68d2a3944250e30e7186f7fd614eabae5a8',
    '3628820f9dc999a44e787546ee8044763d24e3677f7859573e572de44f343602',
    '6eb57bb2ea20ef807dfee3f668b04b68d88a1a78641dff0d59efbe97acb53c5d',
    '41d89c5a05b6ef2366b235e5903956d504fdbec9cdb6f588b49c47b09f455af6',
    'e1e1bf2400ba11d0a8842cf13e43dcaffe9b526ad9ce57a5f70cbfeba962fdf8',
    '9b09280cdb16a6fb52a1224e1e7c91c1f28405fd963163682dda155750f65654',
    'b0b3fc65f2f15bdd93159d5391f701127ddb424d8033f812e646a08d1b88c1cf',
    'b118f0bc5543e4f913be3ba19d7dcc8311ee60c2554b397c11c3156222a186e0',
    '1d602334e518a8632869dd566efcbabbf92443ba80dfce5b0baad2a321f86ec0',
    '93df239e7f0548c9401e0807ae740ef79b65f23680213f5aa77287e90ba1cc75',
    '59a84c9141ff667c52b0b8c8ac17fe0d237343df4eb1586541406b6446406806',
    '7182bceb5793b5dd1f8d10bd56bbf476bdeb75c781c0f1fe0ee1c0348bb71688',
    '313ec2bf246a8a79246aa8c082a5bf4d870637f03366ba6ec1ef508f2277f054',
    '6a97a68af9611b5ca6ce0dfd857c8dd9cca1393170270a11dad032ca923c3467',
    'c6fefd6edd4b61e5c6b5ece6231ef489d6b65b7c065ca4e3bf47a774e8379ac1',
    '7667ddca4c10bfe42377b10db882e36b714806738fae71efcedb099117332e02',
    '27c1328c1090a7864157b11f4322e2f04c68016df1755b1f4c59f8b730f8dc9b',
    '9998fc2def54d1e77e1a48c2a724ff24b0f2a2d3bc9efe577745f08220a59037',
    'ac8a5e8d92ec908592b89f2ca21a6daefe7b846791c5ffb5f7d1c3513db1781f',
    'd0295912a810ba1509942c20621ba6ce022816f5d9cfa69bcb54491be7c5b9a7',
    '5eb6a512b60dafde7ec5b3e2f859f4e00e8d4906df98f24be3d5b5e89b0da5f1',
    'd059feb350fa14c784b0c7eb477e70e63213403e06ed6bfeac8dc2576a6dc579',
    '4472c516d3798073eda32aba789133d83303b8fcd267e5bcd82f130b0f45c270',
    '0a721fb476cf8105d318cbd0af363325bce45fadb89cf3b7935042ff8ca6c338',
    '40b2dcfedc2e7800728cd54f3888b56972dad6156c6184534f6a55ac6b64c706',
    'c1f9a619c3745ed85a2fb03e9c6547cfe45d317b3d2fb6858201bf80914c79a9',
    '2b86d537c0e9454e6d4fa8f9a33711195b1acded0b6a30a900c3b36f8dbe2168',
    '21d182a79e245b4f5b448d8b08c8fd5e71bcc65197e730e72d55f5160b0175e1',
    '200b7edc1919da4495b98c6036a24ec33956de8d5fc7bf1bfa285b5f46007b2d',
    '727b1218023d378afbca9def4874f6316bf1478df22db428973db51a8404a977',
    'f089387534223fcd3ab607cbc6a9d771b09910328fc0af3a648607eea6dd624a',
    '89a0c33845cbbeccb493654c04be5776b78fde01306a9ec1a0195bf7b40029f9',
    '7910eb944d7eb5b0a82b14280bcb0b93bc9c673d047c13e4ccd4841e98b4e60b'];
  ids text[];
  observed text[];
  signed_jobs bigint; signed_slots bigint; generations bigint;
  provider_sum bigint; target_sum bigint; signed_digest text;
  slot_cap constant integer := 22500;
  verified_receipts constant text := 'e4152a956fe36441f1c0b68160493f518780450224b8e1c53aef029f96bd697a';
  verified_provider constant bigint := 168946;
  verified_target constant bigint := 219685;
  scope_pin text;
  batches_pin text;
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
      ORDER BY scope_sha256 FOR UPDATE;
  SELECT encode(sha256(convert_to(string_agg(
      split_part(purpose,' ',4)||':'||split_part(purpose,' ',5)||':'||scope_sha256||':'||
      slot_count::text||':'||max_spend_microusd::text,'|' ORDER BY purpose COLLATE "C"),'UTF8')),'hex')
    INTO scope_pin FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%';
  IF scope_pin IS DISTINCT FROM 'e8d2350f47ab01549b14c26118f6f1a9ba9923c822b834aed88725a0b1af1110'
     OR NOT EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=opening
                    AND enabled AND purpose=label||'IV000 canary' AND slot_count=2 AND max_spend_microusd=45000)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%'
                AND (enabled AND scope_sha256<>ALL(prior_scopes||next_scopes) OR purpose !~ ' IV[0-9]{3} (canary|held)$'))
  THEN RAISE EXCEPTION 'IV approval inventory differs'; END IF;

  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(prior_scopes) AND enabled)<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes) AND enabled) NOT IN (0,cardinality(next_scopes))
     OR (SELECT sum(slot_count) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(next_scopes))<>180
     OR (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND scope_sha256=ANY(next_scopes))<>cardinality(next_scopes)
  THEN RAISE EXCEPTION 'IV phase differs'; END IF;

  WITH registered AS (
    SELECT b.*,left(b.scenario_ids->>0,5) AS prefix
    FROM public.collection_batches b JOIN public.collection_evaluation_rosters r USING(batch_id)
    WHERE b.scenario_ids->>0 ~ '^IV[0-9]{3}-s1$'
      AND b.mode='live' AND b.harness_commit=source_commit
      AND b.experiment_terms_hash='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1'
      AND r.namespace='evaluation' AND r.purpose='evaluation_chat_v1'
      AND r.route_map=jsonb_build_object(model_id,'deepinfra/fp4') AND r.slot_caps=caps
      AND r.canary_slots=ARRAY[0,1] AND r.max_unique_requests=64
      AND b.budgets=caps AND b.prices=jsonb_build_object(model_id,0)
      AND b.models=to_jsonb(array_fill(model_id,ARRAY[20]))
  )
  SELECT array_agg(batch_id),encode(sha256(convert_to(
        string_agg(prefix||':'||batch_id,'|' ORDER BY prefix COLLATE "C"),'UTF8')),'hex')
    INTO ids,batches_pin FROM registered
   WHERE scenario_ids=(SELECT jsonb_agg(prefix||'-s'||i::text ORDER BY i) FROM generate_series(1,20) AS s(i));
  IF batches_pin IS DISTINCT FROM '04b982a8771aba7e281a3ff724d5f8d9410cbd56e56d78c660c8208a6da942b9'
     OR (SELECT count(*) FROM public.collection_batches WHERE scenario_ids->>0 ~ '^IV[0-9]{3}-s1$')<>96
     OR NOT EXISTS (SELECT FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass
                    AND conname='collection_synthetic_key_scope' AND contype='c' AND convalidated)
     OR NOT EXISTS (SELECT FROM public.collection_selected_slots)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                WHERE source_batch=ANY(ids) OR successor_batch=ANY(ids))
  THEN RAISE EXCEPTION 'IV roster or transfer differs'; END IF;

  SELECT array_agg(batch_id) INTO observed FROM public.collection_batches
   WHERE batch_id=ANY(ids) AND left(scenario_ids->>0,5)=ANY(ARRAY['IV000','IV001','IV002','IV003','IV004','IV005']);
  IF cardinality(observed)<>6
     OR (SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE s.purpose LIKE label||'%')<>cardinality(prior_scopes)
     OR (SELECT count(DISTINCT scope_sha256) FROM arena_ops.priority_audit a
         JOIN arena_ops.approved_scopes s USING(scope_sha256)
         WHERE scope_sha256=ANY(prior_scopes) AND a.applied AND a.slot_count=s.slot_count
           AND a.changed_count=s.slot_count AND a.action_counts=jsonb_build_object('add',s.slot_count))<>cardinality(prior_scopes)
     OR (SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(ids))<>120
     OR (SELECT count(*) FROM public.collection_selected_slots j JOIN public.collection_batches b USING(batch_id)
         WHERE j.batch_id=ANY(observed) AND j.work_rank=0 AND j.draw_cap=slot_cap
          AND j.slot BETWEEN 0 AND 19)<>120
     OR EXISTS (SELECT FROM unnest(observed) t(bid) WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)
     OR (SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(ids))<>120
     OR (SELECT count(*) FROM public.collection_calls JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>120
     OR (SELECT count(*) FROM public.collection_vault_dispatches JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>120
     OR (SELECT count(*) FROM public.collection_call_receipts JOIN public.collection_jobs USING(job_id) WHERE batch_id=ANY(ids))<>120
  THEN RAISE EXCEPTION 'IV requires only the approved original activity'; END IF;

    SELECT count(DISTINCT j.job_id),count(DISTINCT (j.batch_id,j.slot)),count(DISTINCT bill.provider_id),
           sum(bill.cost_microusd),sum(j.price_microusd),
           encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),
                    ',' ORDER BY j.batch_id COLLATE "C",j.slot),'UTF8')),'hex')
      INTO signed_jobs,signed_slots,generations,provider_sum,target_sum,signed_digest
      FROM public.collection_jobs j JOIN public.collection_batches b USING(batch_id)
      JOIN public.collection_calls c USING(job_id)
      JOIN public.collection_vault_dispatches d USING(job_id,request_id)
      JOIN public.collection_call_receipts bill USING(job_id,request_id)
     WHERE j.batch_id=ANY(observed) AND j.slot BETWEEN 0 AND 19 AND j.attempt=1
       AND j.mode='live' AND j.harness_commit=source_commit AND j.model=model_id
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
  IF signed_jobs<>120 OR signed_slots<>120 OR generations<>120
     OR signed_digest IS DISTINCT FROM verified_receipts
     OR provider_sum IS DISTINCT FROM verified_provider OR target_sum IS DISTINCT FROM verified_target
  THEN RAISE EXCEPTION 'IV signed evidence, bill or target differs'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(next_scopes) AND NOT enabled;
  IF (SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE label||'%' AND enabled)<>cardinality(prior_scopes||next_scopes)
  THEN RAISE EXCEPTION 'IV new approval inventory differs'; END IF;
END $release$;
COMMIT;
