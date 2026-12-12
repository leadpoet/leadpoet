-- Register the P-panel component gap read rerun under action protocol v2: all 200 units of
-- heldout-P8 and all 200 of V3-BRIEF-REVIEW-DEV at Poet commit 72ed44fa (400 units, 800 slots),
-- with the arms, routes, caps and settings of the migration 922 remainder. Slot 2n is Claude
-- Sonnet 5.5 on google-vertex/global (3,890,000 micro-USD per job) and slot 2n+1 is untuned
-- Inkling-2-Mini on primeintellect/flex (150,000 micro-USD per job), on the same unit. Outputs are
-- evaluation only, with up to 64 requests per job.
--
-- Why: under action protocol v1 a call was {"name", "arguments"}, which reaches the provider as
-- sorted canonical JSON with "arguments" first. Sonnet on google-vertex decodes the strict schema
-- in that order, so it chose the tool by its first argument key and never wrote a file on
-- heldout-P8 (0 of 200 passed). v2 (lab_arena/p_panel_engine_v2.py) keys each call by its tool's
-- name. contact-P9 and contact-P10 have one tool each and keep their v1 results.
--
-- The gateway reaches this roster only through the named-batch check (v1 consume with p_batch,
-- like the 923 and 928 rosters): a v2 request binds to this batch alone, and the job-row list
-- (v2 consume) does not name it, so a v1 request can never be paid on one of its jobs. The
-- generic evaluation guards now also admit an 800-slot multi-turn roster. Admits the canary and
-- remainder queue-priority scope digests: 800 slots and 1,616,000,000 micro-USD of original caps
-- in all, at most 2,100.80 USD of SN71 subnet emissions at the 1.30x reward rate. Requires 929,
-- and 939's withdrawal of the remainder's unissued Sonnet V3-BRIEF-REVIEW-DEV draws.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $register$
DECLARE
 original constant text:='pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa';
 public_v2 constant text:='pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd';
 bounded_v3 constant text:='pool-50a22ff5f7bd980be308923e983292e7966f47c076e73233894e2bc20ad6edf4';
 gate0 constant text:='pool-09d8abb1e7b7b63d53acc95b7c56e10da53e1ab836547923ce038114fcf16611';
 icp_frontier constant text:='pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96';
 gtm_gate0 constant text:='pool-ac42127c05a854210484e62f7191e4157fb286076716d6eeee69fdb59c985d75';
 gtm_sonnet_full constant text:='pool-1f23a6d306fc6da1982559c632ca3139c6b741192a09f96c890e1e398d2b61df';
 gate0_v2 constant text:='pool-c248c10dfb5d95b2232f672659bf8009fe590a202bc3c36956e7e00ef289349d';
 gtm_gate0_v2 constant text:='pool-cb3d63271ff1eea7085878da00bb391f541b70974d1fe76f7ccd0405a9b60fa9';
 gtm_sonnet_v2 constant text:='pool-e029aae0095f09abd5b45166f618735a12b6b8b4051d96a2a0bbddbd0a505d7e';
 gate0_v3 constant text:='pool-0bc9f3454afd94cfd87f0c9451588c574898ed5d46446e1d7cda6a1bcd688d48';
 ranked_sol_sonnet constant text:='pool-0fe37a6f2608c07ed25a9c32ac9ba286ef9566d183cf5f78c9c15ae7b9f72c43';
 gtm_sol_sonnet constant text:='pool-879940d5f045db2df1ff9227bf5bec13e8046b26691cc5b398ac92556631a6f6';
 gtm_open27b constant text:='pool-fa9c7b002b5dff1b51c6df13b0c264cedda16103a8c938e1f2ee9eaaa5ef0415';
 submit_checks constant text:='pool-8885bb585508c15cb30333027e7022b7271baa064125f70a5c9e9b939b465f2f';
 gate0_v4 constant text:='pool-79ede39b650e8d3d7eab18a9fdadaaf788b14c35216ad916f644afda44724234';
 ranked_open27b constant text:='pool-7372ef85eb63447f9eb9193557de089e45615dd7d56e4a71c4847b36f8a20333';
 gtm_kimi_mistral constant text:='pool-c277713e8d771f3d9e85b9a46803c5fed0dd253ad596539ebbe60d3c703edf3b';
 gate0_v5 constant text:='pool-85db70d1bfb3bc982993dd1b2d851f0e3f3d3aa61cfc5ae8102c62ad09d6dfe8';
 ranked_qwen_sol constant text:='pool-945962594a38a22e6f8bb255d00cf42c62aaa1ac9d5ac011d973b638639f8d2d';
 gtm_opus_sol constant text:='pool-8e4bd225a376b4cceba502637e8e104c484153a836b4075b2aab6d301889b5ff';
 ranked_mini_qwen constant text:='pool-7531b48ce0e6e73e21aede6fcadbb7cc767ef90c2f1cb7ee9fcc51847e0883f5';
 gtm_nemotron_flash constant text:='pool-558c992bbb73adeece5e3635909034390f4d884b62943175be25240ac13db9a6';
 gtm_small_mini constant text:='pool-d2fd638bc2f7fdbc4c8b836e1da7eba1068a9338fba96753b38fa9fb771597b0';
 ranked_mini_qwen_v2 constant text:='pool-ea99822650e3a11c8d2b7ed44a0d2194cfba2f0ed9218cc5401141b62d1eb33e';
 ranked_kimi_flash constant text:='pool-3a70221c43c6f17afa3409fd67438262dd52dba628846e25ea517713f6f033ee';
 ranked_small_nemotron constant text:='pool-d236d347d9037313586578a6f3d121e2665befb4ab740775bbf8d56def1bb20a';
 icp_open_qk constant text:='pool-902e532b4b96a676f60286438a88705143121a49542ecea2ba9eee9ae279730b';
 icp_small_flash constant text:='pool-68678c396849f25169ca4c925a519a75735da0d71d31634e6d4ab16a1112fb08';
 ranked_mini_qwen_v3 constant text:='pool-f24367a961d0d8bfd796cd3f9658bfdcffba0855432740cb210bb21b5535b7c8';
 ranked_kimi_flash_v2 constant text:='pool-2219de1e8ef1b6d279011be9a3ca41c3cba020079969443bab322f97f93c6748';
 ranked_small_nemotron_v2 constant text:='pool-8756a21a912daebcff87061d1a5bf66b85c225e7157a990d9be9f6c76959246e';
 submit_checks_v2 constant text:='pool-a0599b154360bbcf83801e5e77724d8f91f4850a85cd1576b55e0ed1d3e57945';
 ranked_mini_qwen_v4 constant text:='pool-eecc3652f1b9e6b13dcae3d9621c7c5c98cd6ebd1588d52e7dba8eb8f2f2400c';
 ranked_kimi_flash_v3 constant text:='pool-ade865f1c0c30f5375f96c41224b114085a360d08485cd562f6f0258de3dcc04';
 ranked_small_nemotron_v3 constant text:='pool-7d5a00261af76a0f2d5fc9d7e9ba6770a9c0d10e5d8ec8d3fc0e144504e98c26';
 gtm_mini_luna constant text:='pool-4c21987dc38a55826ff28a80b4f1ab50bf26a5c2d1afba64d6de61c3fba4a640';
 gtm_mini_off_luna constant text:='pool-d4c341533a85e6ead5bcf9f49288e5183638bdf363f1fd3d1f4043c0557371fb';
 submit_checks_v3 constant text:='pool-0a56f3dab21db42cf5e9e5cee26980dd7d75daad8ab895d3dc8565201cb84ca3';
 ranked_mini_qwen_v5 constant text:='pool-9adfd9ff37eb61ce071251137d1c0459d8759b12589e1c047158c447c35f9e13';
 icp_mini_luna constant text:='pool-6cfde0685cd7619321e069ca4aaa9af1b3a925bd8c08369fba34978f616b780d';
 ranked_mini_luna constant text:='pool-88a760d9767a3c4bdfa138934bb45a0686033b40476d3d3ef08ea9c362b8843c';
 qwen_submit_checks constant text:='pool-c9a95baecf6bafb4073e73ae5e41685f9d577ccc21c8d1b34f819abfeeeee411';
 p_panel_price_check constant text:='pool-959c74246bae25664e7bd492daa512059339e1fed3fc6c563a5d3f70114fb721';
 email_mini constant text:='pool-05fada4d3bb1c354c2da553c52fbecd9934ef6dc89f8b07a0f599fb49e55b648';
 email_kimi constant text:='pool-7c66c7cfc67336663eb7595e9ed78bc7fa06423b1b76293692bdb21c038995d8';
 email_mistral constant text:='pool-e7594d5dae8e3b3bb106d9de79a4ee2ed9eb872ea3e9000b2168b2d781be0be8';
 email_flash constant text:='pool-2340ce2dc85676ef5b665576145191d9221e50657a4d8feed55425fe12d9ac8a';
 email_luna constant text:='pool-50646742adb42306a426d1dbc008bfe72f036f59b9c9e9a35cd5fca8a6070721';
 email_sol constant text:='pool-3b82e91511b113d6ff9db044f4884881830ea486571969be08ba820db07d7bb9';
 p_panel_remainder constant text:='pool-04db66531b1318264cea04c6e40f14500b43436efb488b12d224803a1511397b';
 email_kimi_off constant text:='pool-3b1bbafe8b0d90bee5bf7e323625a9c3b7cb2fdeb26235108c06b7d7ae8fd00c';
 email_mistral_off constant text:='pool-2d4a19a7d50400d7d58122ff43cdbf25b5a25b937c1ead0b469c5a5769d6e877';
 email_mistral_low constant text:='pool-34538f54832d65a04277d974a200ad5bbc4997d93f58053e504ae93fd0a0d031';
 pp_open_qwen_deepseek constant text:='pool-229354a5556900de9046e521a90c3abf390e71faca4569189de6fdcb36a64e99';
 pp_open_kimi_mistral constant text:='pool-907e0816645f1e0ce19ddcfad15ef4034c786d4041cf2f941d1147fa550b3578';
 pp_open_nemotron_flash constant text:='pool-5f542f2c86f65184b0488c2f3c0981e71babfffa8c11f86530e7345f51b2eca6';
 p_panel_rerun constant text:='pool-482694d46c8644059ac316ebd0bb564489380791ff4ef0f6d01d5353c4b763e7';
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 sonnet constant text:='anthropic/claude-sonnet-5.5';
 mini constant text:='thinkingmachines/inkling-2-mini';
 pp_routes constant jsonb:=jsonb_build_object(sonnet,'google-vertex/global',mini,'primeintellect/flex');
 pp_caps constant jsonb:=jsonb_build_object(sonnet,3890000,mini,150000);
 pp_prices constant jsonb:=jsonb_build_object(sonnet,0,mini,0);
 -- One scenario per unit, in slot-pair order: collection_p_panel_spec.plan("rerun").
 pp_units constant jsonb:='["PH8-s40000000","PH8-s40000001","PH8-s40000002","PH8-s40000003","PH8-s40000004","PH8-s40000005","PH8-s40000006","PH8-s40000007",
  "PH8-s40000008","PH8-s40000009","PH8-s40000010","PH8-s40000011","PH8-s40000012","PH8-s40000013","PH8-s40000014","PH8-s40000015",
  "PH8-s40000016","PH8-s40000017","PH8-s40000018","PH8-s40000019","PH8-s40000020","PH8-s40000021","PH8-s40000022","PH8-s40000023",
  "PH8-s40000024","PH8-s40000025","PH8-s40000026","PH8-s40000027","PH8-s40000028","PH8-s40000029","PH8-s40000030","PH8-s40000031",
  "PH8-s40000032","PH8-s40000033","PH8-s40000034","PH8-s40000035","PH8-s40000036","PH8-s40000037","PH8-s40000038","PH8-s40000039",
  "PH8-s40000040","PH8-s40000041","PH8-s40000042","PH8-s40000043","PH8-s40000044","PH8-s40000045","PH8-s40000046","PH8-s40000047",
  "PH8-s40000048","PH8-s40000049","PH8-s40000050","PH8-s40000051","PH8-s40000052","PH8-s40000053","PH8-s40000054","PH8-s40000055",
  "PH8-s40000056","PH8-s40000057","PH8-s40000058","PH8-s40000059","PH8-s40000060","PH8-s40000061","PH8-s40000062","PH8-s40000063",
  "PH8-s40000064","PH8-s40000065","PH8-s40000066","PH8-s40000067","PH8-s40000068","PH8-s40000069","PH8-s40000070","PH8-s40000071",
  "PH8-s40000072","PH8-s40000073","PH8-s40000074","PH8-s40000075","PH8-s40000076","PH8-s40000077","PH8-s40000078","PH8-s40000079",
  "PH8-s40000080","PH8-s40000081","PH8-s40000082","PH8-s40000083","PH8-s40000084","PH8-s40000085","PH8-s40000086","PH8-s40000087",
  "PH8-s40000088","PH8-s40000089","PH8-s40000090","PH8-s40000091","PH8-s40000092","PH8-s40000093","PH8-s40000094","PH8-s40000095",
  "PH8-s40000096","PH8-s40000097","PH8-s40000098","PH8-s40000099","PH8-s40000100","PH8-s40000101","PH8-s40000102","PH8-s40000103",
  "PH8-s40000104","PH8-s40000105","PH8-s40000106","PH8-s40000107","PH8-s40000108","PH8-s40000109","PH8-s40000110","PH8-s40000111",
  "PH8-s40000112","PH8-s40000113","PH8-s40000114","PH8-s40000115","PH8-s40000116","PH8-s40000117","PH8-s40000118","PH8-s40000119",
  "PH8-s40000120","PH8-s40000121","PH8-s40000122","PH8-s40000123","PH8-s40000124","PH8-s40000125","PH8-s40000126","PH8-s40000127",
  "PH8-s40000128","PH8-s40000129","PH8-s40000130","PH8-s40000131","PH8-s40000132","PH8-s40000133","PH8-s40000134","PH8-s40000135",
  "PH8-s40000136","PH8-s40000137","PH8-s40000138","PH8-s40000139","PH8-s40000140","PH8-s40000141","PH8-s40000142","PH8-s40000143",
  "PH8-s40000144","PH8-s40000145","PH8-s40000146","PH8-s40000147","PH8-s40000148","PH8-s40000149","PH8-s40000150","PH8-s40000151",
  "PH8-s40000152","PH8-s40000153","PH8-s40000154","PH8-s40000155","PH8-s40000156","PH8-s40000157","PH8-s40000158","PH8-s40000159",
  "PH8-s40000160","PH8-s40000161","PH8-s40000162","PH8-s40000163","PH8-s40000164","PH8-s40000165","PH8-s40000166","PH8-s40000167",
  "PH8-s40000168","PH8-s40000169","PH8-s40000170","PH8-s40000171","PH8-s40000172","PH8-s40000173","PH8-s40000174","PH8-s40000175",
  "PH8-s40000176","PH8-s40000177","PH8-s40000178","PH8-s40000179","PH8-s40000180","PH8-s40000181","PH8-s40000182","PH8-s40000183",
  "PH8-s40000184","PH8-s40000185","PH8-s40000186","PH8-s40000187","PH8-s40000188","PH8-s40000189","PH8-s40000190","PH8-s40000191",
  "PH8-s40000192","PH8-s40000193","PH8-s40000194","PH8-s40000195","PH8-s40000196","PH8-s40000197","PH8-s40000198","PH8-s40000199",
  "PBR-s1","PBR-s2","PBR-s3","PBR-s4","PBR-s5","PBR-s6","PBR-s7","PBR-s8",
  "PBR-s9","PBR-s10","PBR-s11","PBR-s12","PBR-s13","PBR-s14","PBR-s15","PBR-s16",
  "PBR-s17","PBR-s18","PBR-s19","PBR-s20","PBR-s21","PBR-s22","PBR-s23","PBR-s24",
  "PBR-s25","PBR-s26","PBR-s27","PBR-s28","PBR-s29","PBR-s30","PBR-s31","PBR-s32",
  "PBR-s33","PBR-s34","PBR-s35","PBR-s36","PBR-s37","PBR-s38","PBR-s39","PBR-s40",
  "PBR-s41","PBR-s42","PBR-s43","PBR-s44","PBR-s45","PBR-s46","PBR-s47","PBR-s48",
  "PBR-s49","PBR-s50","PBR-s51","PBR-s52","PBR-s53","PBR-s54","PBR-s55","PBR-s56",
  "PBR-s57","PBR-s58","PBR-s59","PBR-s60","PBR-s61","PBR-s62","PBR-s63","PBR-s64",
  "PBR-s65","PBR-s66","PBR-s67","PBR-s68","PBR-s69","PBR-s70","PBR-s71","PBR-s72",
  "PBR-s73","PBR-s74","PBR-s75","PBR-s76","PBR-s77","PBR-s78","PBR-s79","PBR-s80",
  "PBR-s81","PBR-s82","PBR-s83","PBR-s84","PBR-s85","PBR-s86","PBR-s87","PBR-s88",
  "PBR-s89","PBR-s90","PBR-s91","PBR-s92","PBR-s93","PBR-s94","PBR-s95","PBR-s96",
  "PBR-s97","PBR-s98","PBR-s99","PBR-s100","PBR-s101","PBR-s102","PBR-s103","PBR-s104",
  "PBR-s105","PBR-s106","PBR-s107","PBR-s108","PBR-s109","PBR-s110","PBR-s111","PBR-s112",
  "PBR-s113","PBR-s114","PBR-s115","PBR-s116","PBR-s117","PBR-s118","PBR-s119","PBR-s120",
  "PBR-s121","PBR-s122","PBR-s123","PBR-s124","PBR-s125","PBR-s126","PBR-s127","PBR-s128",
  "PBR-s129","PBR-s130","PBR-s131","PBR-s132","PBR-s133","PBR-s134","PBR-s135","PBR-s136",
  "PBR-s137","PBR-s138","PBR-s139","PBR-s140","PBR-s141","PBR-s142","PBR-s143","PBR-s144",
  "PBR-s145","PBR-s146","PBR-s147","PBR-s148","PBR-s149","PBR-s150","PBR-s151","PBR-s152",
  "PBR-s153","PBR-s154","PBR-s155","PBR-s156","PBR-s157","PBR-s158","PBR-s159","PBR-s160",
  "PBR-s161","PBR-s162","PBR-s163","PBR-s164","PBR-s165","PBR-s166","PBR-s167","PBR-s168",
  "PBR-s169","PBR-s170","PBR-s171","PBR-s172","PBR-s173","PBR-s174","PBR-s175","PBR-s176",
  "PBR-s177","PBR-s178","PBR-s179","PBR-s180","PBR-s181","PBR-s182","PBR-s183","PBR-s184",
  "PBR-s185","PBR-s186","PBR-s187","PBR-s188","PBR-s189","PBR-s190","PBR-s191","PBR-s192",
  "PBR-s193","PBR-s194","PBR-s195","PBR-s196","PBR-s197","PBR-s198","PBR-s199","PBR-s200"]'::jsonb;
 pp_scenarios jsonb; pp_models jsonb;
 known text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet_full)||','||quote_literal(gate0_v2)||','||quote_literal(gtm_gate0_v2)||','||quote_literal(gtm_sonnet_v2)||','||quote_literal(gate0_v3)||','||quote_literal(ranked_sol_sonnet)||','||quote_literal(gtm_sol_sonnet)||','||quote_literal(gtm_open27b)||','||quote_literal(submit_checks)||','||quote_literal(gate0_v4)||','||quote_literal(ranked_open27b)||','||quote_literal(gtm_kimi_mistral)||','||quote_literal(gate0_v5)||','||quote_literal(ranked_qwen_sol)||','||quote_literal(gtm_opus_sol)||','||quote_literal(ranked_mini_qwen)||','||quote_literal(gtm_nemotron_flash)||','||quote_literal(gtm_small_mini)||','||quote_literal(ranked_mini_qwen_v2)||','||quote_literal(ranked_kimi_flash)||','||quote_literal(ranked_small_nemotron)||','||quote_literal(icp_open_qk)||','||quote_literal(icp_small_flash)||','||quote_literal(ranked_mini_qwen_v3)||','||quote_literal(ranked_kimi_flash_v2)||','||quote_literal(ranked_small_nemotron_v2)||','||quote_literal(submit_checks_v2)||','||quote_literal(ranked_mini_qwen_v4)||','||quote_literal(ranked_kimi_flash_v3)||','||quote_literal(ranked_small_nemotron_v3)||','||quote_literal(gtm_mini_luna)||','||quote_literal(gtm_mini_off_luna)||','||quote_literal(submit_checks_v3)||','||quote_literal(ranked_mini_qwen_v5)||','||quote_literal(icp_mini_luna)||','||quote_literal(ranked_mini_luna)||','||quote_literal(qwen_submit_checks)||','||quote_literal(p_panel_price_check)||','||quote_literal(email_mini)||','||quote_literal(email_kimi)||','||quote_literal(email_mistral)||','||quote_literal(email_flash)||','||quote_literal(email_luna)||','||quote_literal(email_sol);
 marker text:=known||','||quote_literal(p_panel_remainder)||','||quote_literal(email_kimi_off)||','||quote_literal(email_mistral_off)||','||quote_literal(email_mistral_low)||','||quote_literal(pp_open_qwen_deepseek)||','||quote_literal(pp_open_kimi_mistral)||','||quote_literal(pp_open_nemotron_flash)||')';
 extended text:=known||','||quote_literal(p_panel_remainder)||','||quote_literal(email_kimi_off)||','||quote_literal(email_mistral_off)||','||quote_literal(email_mistral_low)||','||quote_literal(pp_open_qwen_deepseek)||','||quote_literal(pp_open_kimi_mistral)||','||quote_literal(pp_open_nemotron_flash)||','||quote_literal(p_panel_rerun)||')';
 dispatch_fn regprocedure:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 consume_fn regprocedure:='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure;
 guard_fn regprocedure:='public.collection_evaluation_job_guard_v1()'::regprocedure;
 f regprocedure; body text; attrs jsonb; expected integer; old_text text; new_text text;
 old_dispatch text; new_dispatch text;
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=pp_open_nemotron_flash)
 THEN RAISE EXCEPTION 'migration 940 requires migration 929'; END IF;
 -- The rerun replaces the remainder's Sonnet V3-BRIEF-REVIEW-DEV runs: 939 must have withdrawn
 -- every one of those draws that has no job yet.
 IF EXISTS (SELECT FROM public.collection_selected_slots t
            WHERE t.batch_id=p_panel_remainder AND t.slot BETWEEN 380 AND 758 AND t.slot%2=0
              AND NOT EXISTS (SELECT FROM public.collection_jobs j WHERE j.batch_id=t.batch_id AND j.slot=t.slot))
 THEN RAISE EXCEPTION 'migration 940 requires migration 939'; END IF;

 -- The 400 units are exactly the heldout-P8 and V3-BRIEF-REVIEW-DEV units of the gap read's price
 -- check and remainder, which together hold each panel's 200 units once.
 SELECT jsonb_agg(pp_units->(slot/2) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN sonnet ELSE mini END ORDER BY slot)
 INTO pp_scenarios,pp_models FROM generate_series(0,799) slots(slot);
 IF jsonb_array_length(pp_units)<>400 OR jsonb_array_length(pp_scenarios)<>800
    OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(pp_units) u)<>400
    OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(pp_units) u WHERE u ~ '^(PH8|PBR)-s[1-9][0-9]{0,7}$')<>400
    OR (SELECT array_agg(DISTINCT u ORDER BY u) FROM public.collection_batches b, jsonb_array_elements_text(b.scenario_ids) u
        WHERE b.batch_id IN (p_panel_price_check,p_panel_remainder) AND u ~ '^(PH8|PBR)-')
       IS DISTINCT FROM (SELECT array_agg(u ORDER BY u) FROM jsonb_array_elements_text(pp_units) u)
 THEN RAISE EXCEPTION 'p-panel rerun units differ from the gap read'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(p_panel_rerun,'evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=p_panel_rerun
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'p-panel rerun evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(p_panel_rerun,'live',poet_commit,pp_scenarios,pp_models,pp_prices,pp_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=p_panel_rerun
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',poet_commit,pp_scenarios,pp_models,pp_prices,pp_caps,terms))
 THEN RAISE EXCEPTION 'p-panel rerun batch conflict'; END IF;

 FOR f,expected IN SELECT * FROM (VALUES
  ('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure,1),
  ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
  ('public.collection_reward_job_guard_v1()'::regprocedure,2),
  ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
  ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
 ) AS targets(fn,n) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,extended))=expected+1 AND strpos(body,marker)=0 THEN CONTINUE; END IF;
  IF cardinality(string_to_array(body,marker))<>expected+1 OR strpos(body,p_panel_rerun)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- The rerun is multi-turn like the gap read: 800 slots keep the roster's 64 requests.
 FOR f,old_text,new_text,expected IN SELECT * FROM (VALUES
  (guard_fn,'total NOT IN (72,80,96,160,200,600,1520)','total NOT IN (72,80,96,160,200,600,800,1520)',1),
  (consume_fn,'total NOT IN (72,80,96,160,200,600,1520)','total NOT IN (72,80,96,160,200,600,800,1520)',1)
 ) AS sizes(fn,o,n,c) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF strpos(body,new_text)>0 AND strpos(body,old_text)=0 THEN CONTINUE; END IF;
  -- consume_fn keeps 911's single-turn sizes, so 800 slots keep the roster's 64 requests.
  IF cardinality(string_to_array(body,old_text))<>expected+1 OR strpos(body,new_text)>0
     OR (f=consume_fn AND strpos(body,'CASE WHEN total IN (96,160,200,600) THEN 1')=0) THEN
   RAISE EXCEPTION 'unexpected evaluation roster sizes in %',f;
  END IF;
  EXECUTE replace(body,old_text,new_text);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=dispatch_fn AND p.proowner='lab_arena_owner'::regrole;
 old_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet_full,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5,ranked_mini_qwen,gtm_small_mini,ranked_mini_qwen_v2,ranked_mini_qwen_v3,submit_checks_v2,ranked_mini_qwen_v4,gtm_mini_luna,gtm_mini_off_luna,submit_checks_v3,ranked_mini_qwen_v5,icp_mini_luna,ranked_mini_luna,p_panel_price_check,email_mini,p_panel_remainder);
 new_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet_full,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5,ranked_mini_qwen,gtm_small_mini,ranked_mini_qwen_v2,ranked_mini_qwen_v3,submit_checks_v2,ranked_mini_qwen_v4,gtm_mini_luna,gtm_mini_off_luna,submit_checks_v3,ranked_mini_qwen_v5,icp_mini_luna,ranked_mini_luna,p_panel_price_check,email_mini,p_panel_remainder,p_panel_rerun);
 IF strpos(body,new_dispatch)=0 THEN
  IF cardinality(string_to_array(body,old_dispatch))<>2 THEN
   RAISE EXCEPTION 'unexpected mini dispatch guard in %',dispatch_fn;
  END IF;
  EXECUTE replace(body,old_dispatch,new_dispatch);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=dispatch_fn) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'dispatch function privileges changed'; END IF;
 END IF;

 SELECT pg_get_expr(conbin,conrelid) INTO STRICT body FROM pg_constraint
 WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_synthetic_key_scope' AND contype='c';
 IF strpos(body,p_panel_rerun)=0 THEN
  IF strpos(body,pp_open_nemotron_flash)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($c$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 799 AND scenario_id ~ '^(PH8|PBR)-s[1-9][0-9]{0,7}$'
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 3890000 ELSE 150000 END
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$c$,
    body,p_panel_rerun,sonnet,mini);
 END IF;

 -- No change to collection_consume_evaluation_request_v2: its job-row list must not name this batch.
 IF strpos(pg_get_functiondef('public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure),p_panel_rerun)>0
 THEN RAISE EXCEPTION 'the v1 job-row path names the v2 rerun batch'; END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('47faf88f625020b0a8b6bf857c844e9a550f4c30f81503e73887be3d71bceeae',
    'SN71 P-panel component gap rerun (action protocol v2) Sonnet-5.5+Inkling-2-Mini canary (2 slots, PH8-s40000000)',2,4040000),
   ('da5ef6226cc4720344bb9b93fc453d9c7b8959ebb5447e37174e01810019de62',
    'SN71 P-panel component gap rerun (action protocol v2) Sonnet-5.5+Inkling-2-Mini remainder (798 slots, 399 units)',798,1611960000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('47faf88f625020b0a8b6bf857c844e9a550f4c30f81503e73887be3d71bceeae',2,4040000::bigint),
        ('da5ef6226cc4720344bb9b93fc453d9c7b8959ebb5447e37174e01810019de62',798,1611960000::bigint)))
     <> 2 THEN
   RAISE EXCEPTION 'approved 940 evaluation scopes differ';
  END IF;
 END IF;
END $register$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
