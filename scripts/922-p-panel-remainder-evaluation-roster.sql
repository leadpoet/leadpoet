-- Register the P-panel component gap read remainder: the other 190 units of each of Poet's four
-- sandbox panels (760 units of heldout-P8, V3-BRIEF-REVIEW-DEV, contact-P9 and contact-P10) at Poet
-- commit 72ed44fa, with the arms and settings of the migration 910 price check. Slot 2n is Claude
-- Sonnet 5.5 on google-vertex/global (3,890,000 micro-USD per job) and slot 2n+1 is untuned
-- Inkling-2-Mini on primeintellect/flex (150,000 micro-USD per job), on the same unit. Outputs are
-- evaluation only, with up to 64 requests per job. The generic evaluation guards now also admit a
-- 1,520-slot multi-turn roster. Admits the canary and remainder queue-priority scope digests
-- (3,070,400,000 micro-USD of original caps in all). Requires migration 911.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

CREATE TEMP TABLE eval_922_acl ON COMMIT DROP AS
 SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') AS had_create
 FROM pg_namespace WHERE nspname='public';
GRANT CREATE ON SCHEMA public TO lab_arena_owner;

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
 poet_commit constant text:='72ed44fa16d32900b12ee345972a1f7391830255';
 terms constant text:='sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1';
 sonnet constant text:='anthropic/claude-sonnet-5.5';
 mini constant text:='thinkingmachines/inkling-2-mini';
 pp_routes constant jsonb:=jsonb_build_object(sonnet,'google-vertex/global',mini,'primeintellect/flex');
 pp_caps constant jsonb:=jsonb_build_object(sonnet,3890000,mini,150000);
 pp_prices constant jsonb:=jsonb_build_object(sonnet,0,mini,0);
 -- One scenario per unit, in slot-pair order: collection_p_panel_spec.plan("remainder").
 pp_units constant jsonb:='["PH8-s40000000","PH8-s40000001","PH8-s40000002","PH8-s40000003","PH8-s40000004","PH8-s40000005","PH8-s40000006","PH8-s40000007",
  "PH8-s40000008","PH8-s40000009","PH8-s40000011","PH8-s40000012","PH8-s40000013","PH8-s40000014","PH8-s40000015","PH8-s40000016",
  "PH8-s40000017","PH8-s40000018","PH8-s40000019","PH8-s40000020","PH8-s40000021","PH8-s40000022","PH8-s40000023","PH8-s40000024",
  "PH8-s40000025","PH8-s40000026","PH8-s40000027","PH8-s40000029","PH8-s40000030","PH8-s40000031","PH8-s40000032","PH8-s40000033",
  "PH8-s40000034","PH8-s40000035","PH8-s40000036","PH8-s40000037","PH8-s40000038","PH8-s40000039","PH8-s40000040","PH8-s40000041",
  "PH8-s40000042","PH8-s40000043","PH8-s40000044","PH8-s40000046","PH8-s40000047","PH8-s40000048","PH8-s40000049","PH8-s40000050",
  "PH8-s40000051","PH8-s40000052","PH8-s40000054","PH8-s40000055","PH8-s40000057","PH8-s40000058","PH8-s40000059","PH8-s40000060",
  "PH8-s40000061","PH8-s40000062","PH8-s40000063","PH8-s40000064","PH8-s40000065","PH8-s40000066","PH8-s40000067","PH8-s40000068",
  "PH8-s40000071","PH8-s40000072","PH8-s40000073","PH8-s40000074","PH8-s40000075","PH8-s40000076","PH8-s40000077","PH8-s40000078",
  "PH8-s40000079","PH8-s40000080","PH8-s40000081","PH8-s40000082","PH8-s40000083","PH8-s40000084","PH8-s40000085","PH8-s40000086",
  "PH8-s40000087","PH8-s40000088","PH8-s40000089","PH8-s40000090","PH8-s40000091","PH8-s40000092","PH8-s40000093","PH8-s40000094",
  "PH8-s40000095","PH8-s40000096","PH8-s40000097","PH8-s40000098","PH8-s40000099","PH8-s40000100","PH8-s40000101","PH8-s40000102",
  "PH8-s40000103","PH8-s40000104","PH8-s40000105","PH8-s40000106","PH8-s40000108","PH8-s40000109","PH8-s40000110","PH8-s40000111",
  "PH8-s40000112","PH8-s40000113","PH8-s40000114","PH8-s40000115","PH8-s40000116","PH8-s40000117","PH8-s40000118","PH8-s40000119",
  "PH8-s40000120","PH8-s40000121","PH8-s40000122","PH8-s40000123","PH8-s40000124","PH8-s40000125","PH8-s40000126","PH8-s40000127",
  "PH8-s40000128","PH8-s40000129","PH8-s40000130","PH8-s40000132","PH8-s40000133","PH8-s40000134","PH8-s40000135","PH8-s40000136",
  "PH8-s40000137","PH8-s40000138","PH8-s40000139","PH8-s40000140","PH8-s40000141","PH8-s40000142","PH8-s40000143","PH8-s40000144",
  "PH8-s40000145","PH8-s40000146","PH8-s40000147","PH8-s40000148","PH8-s40000149","PH8-s40000150","PH8-s40000151","PH8-s40000152",
  "PH8-s40000153","PH8-s40000154","PH8-s40000155","PH8-s40000156","PH8-s40000157","PH8-s40000158","PH8-s40000159","PH8-s40000160",
  "PH8-s40000161","PH8-s40000162","PH8-s40000163","PH8-s40000164","PH8-s40000165","PH8-s40000166","PH8-s40000167","PH8-s40000168",
  "PH8-s40000169","PH8-s40000170","PH8-s40000171","PH8-s40000172","PH8-s40000173","PH8-s40000174","PH8-s40000175","PH8-s40000176",
  "PH8-s40000177","PH8-s40000178","PH8-s40000179","PH8-s40000180","PH8-s40000181","PH8-s40000183","PH8-s40000184","PH8-s40000185",
  "PH8-s40000186","PH8-s40000187","PH8-s40000188","PH8-s40000189","PH8-s40000190","PH8-s40000191","PH8-s40000192","PH8-s40000193",
  "PH8-s40000194","PH8-s40000195","PH8-s40000196","PH8-s40000197","PH8-s40000198","PH8-s40000199","PBR-s2","PBR-s3",
  "PBR-s4","PBR-s5","PBR-s6","PBR-s7","PBR-s8","PBR-s9","PBR-s10","PBR-s11",
  "PBR-s12","PBR-s13","PBR-s14","PBR-s15","PBR-s16","PBR-s17","PBR-s18","PBR-s19",
  "PBR-s20","PBR-s21","PBR-s22","PBR-s23","PBR-s24","PBR-s25","PBR-s26","PBR-s27",
  "PBR-s28","PBR-s29","PBR-s30","PBR-s31","PBR-s32","PBR-s33","PBR-s34","PBR-s35",
  "PBR-s36","PBR-s37","PBR-s38","PBR-s40","PBR-s41","PBR-s42","PBR-s43","PBR-s45",
  "PBR-s46","PBR-s47","PBR-s48","PBR-s49","PBR-s50","PBR-s51","PBR-s52","PBR-s53",
  "PBR-s55","PBR-s56","PBR-s57","PBR-s58","PBR-s59","PBR-s60","PBR-s61","PBR-s62",
  "PBR-s63","PBR-s64","PBR-s65","PBR-s66","PBR-s67","PBR-s68","PBR-s69","PBR-s70",
  "PBR-s71","PBR-s72","PBR-s73","PBR-s74","PBR-s75","PBR-s76","PBR-s77","PBR-s78",
  "PBR-s80","PBR-s81","PBR-s82","PBR-s83","PBR-s84","PBR-s85","PBR-s86","PBR-s87",
  "PBR-s88","PBR-s90","PBR-s91","PBR-s92","PBR-s93","PBR-s94","PBR-s95","PBR-s96",
  "PBR-s97","PBR-s98","PBR-s99","PBR-s100","PBR-s101","PBR-s102","PBR-s103","PBR-s104",
  "PBR-s105","PBR-s106","PBR-s107","PBR-s108","PBR-s110","PBR-s111","PBR-s112","PBR-s113",
  "PBR-s114","PBR-s115","PBR-s116","PBR-s117","PBR-s118","PBR-s119","PBR-s120","PBR-s121",
  "PBR-s122","PBR-s123","PBR-s124","PBR-s125","PBR-s126","PBR-s127","PBR-s128","PBR-s129",
  "PBR-s130","PBR-s131","PBR-s132","PBR-s133","PBR-s134","PBR-s135","PBR-s136","PBR-s137",
  "PBR-s139","PBR-s140","PBR-s141","PBR-s142","PBR-s143","PBR-s144","PBR-s145","PBR-s146",
  "PBR-s147","PBR-s148","PBR-s149","PBR-s150","PBR-s151","PBR-s152","PBR-s153","PBR-s154",
  "PBR-s155","PBR-s156","PBR-s158","PBR-s159","PBR-s160","PBR-s161","PBR-s162","PBR-s163",
  "PBR-s164","PBR-s165","PBR-s166","PBR-s167","PBR-s168","PBR-s169","PBR-s170","PBR-s171",
  "PBR-s172","PBR-s173","PBR-s174","PBR-s175","PBR-s176","PBR-s177","PBR-s178","PBR-s179",
  "PBR-s180","PBR-s181","PBR-s182","PBR-s183","PBR-s184","PBR-s185","PBR-s186","PBR-s187",
  "PBR-s188","PBR-s190","PBR-s191","PBR-s192","PBR-s193","PBR-s194","PBR-s195","PBR-s196",
  "PBR-s197","PBR-s198","PBR-s199","PBR-s200","PC9-s40000000","PC9-s40000001","PC9-s40000002","PC9-s40000003",
  "PC9-s40000004","PC9-s40000005","PC9-s40000006","PC9-s40000007","PC9-s40000008","PC9-s40000009","PC9-s40000010","PC9-s40000011",
  "PC9-s40000012","PC9-s40000013","PC9-s40000014","PC9-s40000015","PC9-s40000016","PC9-s40000017","PC9-s40000018","PC9-s40000019",
  "PC9-s40000020","PC9-s40000021","PC9-s40000022","PC9-s40000023","PC9-s40000024","PC9-s40000025","PC9-s40000026","PC9-s40000028",
  "PC9-s40000029","PC9-s40000030","PC9-s40000031","PC9-s40000032","PC9-s40000033","PC9-s40000034","PC9-s40000035","PC9-s40000036",
  "PC9-s40000037","PC9-s40000038","PC9-s40000039","PC9-s40000040","PC9-s40000041","PC9-s40000042","PC9-s40000043","PC9-s40000044",
  "PC9-s40000045","PC9-s40000046","PC9-s40000047","PC9-s40000048","PC9-s40000049","PC9-s40000050","PC9-s40000051","PC9-s40000052",
  "PC9-s40000053","PC9-s40000054","PC9-s40000055","PC9-s40000056","PC9-s40000057","PC9-s40000058","PC9-s40000059","PC9-s40000060",
  "PC9-s40000061","PC9-s40000062","PC9-s40000063","PC9-s40000064","PC9-s40000065","PC9-s40000066","PC9-s40000067","PC9-s40000068",
  "PC9-s40000069","PC9-s40000070","PC9-s40000071","PC9-s40000072","PC9-s40000073","PC9-s40000074","PC9-s40000075","PC9-s40000076",
  "PC9-s40000077","PC9-s40000078","PC9-s40000079","PC9-s40000080","PC9-s40000081","PC9-s40000082","PC9-s40000083","PC9-s40000084",
  "PC9-s40000086","PC9-s40000087","PC9-s40000088","PC9-s40000089","PC9-s40000090","PC9-s40000091","PC9-s40000092","PC9-s40000093",
  "PC9-s40000094","PC9-s40000095","PC9-s40000096","PC9-s40000098","PC9-s40000099","PC9-s40000100","PC9-s40000101","PC9-s40000102",
  "PC9-s40000103","PC9-s40000104","PC9-s40000105","PC9-s40000106","PC9-s40000107","PC9-s40000109","PC9-s40000110","PC9-s40000111",
  "PC9-s40000112","PC9-s40000113","PC9-s40000114","PC9-s40000115","PC9-s40000116","PC9-s40000117","PC9-s40000118","PC9-s40000119",
  "PC9-s40000120","PC9-s40000122","PC9-s40000123","PC9-s40000124","PC9-s40000125","PC9-s40000126","PC9-s40000127","PC9-s40000129",
  "PC9-s40000130","PC9-s40000132","PC9-s40000133","PC9-s40000134","PC9-s40000135","PC9-s40000136","PC9-s40000137","PC9-s40000138",
  "PC9-s40000139","PC9-s40000140","PC9-s40000141","PC9-s40000142","PC9-s40000143","PC9-s40000144","PC9-s40000145","PC9-s40000146",
  "PC9-s40000147","PC9-s40000148","PC9-s40000149","PC9-s40000150","PC9-s40000151","PC9-s40000152","PC9-s40000153","PC9-s40000154",
  "PC9-s40000156","PC9-s40000157","PC9-s40000158","PC9-s40000159","PC9-s40000160","PC9-s40000162","PC9-s40000163","PC9-s40000164",
  "PC9-s40000165","PC9-s40000166","PC9-s40000167","PC9-s40000168","PC9-s40000169","PC9-s40000170","PC9-s40000171","PC9-s40000172",
  "PC9-s40000173","PC9-s40000174","PC9-s40000175","PC9-s40000176","PC9-s40000177","PC9-s40000178","PC9-s40000180","PC9-s40000181",
  "PC9-s40000182","PC9-s40000183","PC9-s40000184","PC9-s40000185","PC9-s40000186","PC9-s40000187","PC9-s40000188","PC9-s40000189",
  "PC9-s40000190","PC9-s40000191","PC9-s40000192","PC9-s40000193","PC9-s40000194","PC9-s40000195","PC9-s40000196","PC9-s40000197",
  "PC9-s40000198","PC9-s40000199","PC10-s40000001","PC10-s40000002","PC10-s40000003","PC10-s40000004","PC10-s40000005","PC10-s40000006",
  "PC10-s40000007","PC10-s40000008","PC10-s40000009","PC10-s40000010","PC10-s40000011","PC10-s40000012","PC10-s40000013","PC10-s40000014",
  "PC10-s40000015","PC10-s40000016","PC10-s40000017","PC10-s40000018","PC10-s40000019","PC10-s40000020","PC10-s40000021","PC10-s40000022",
  "PC10-s40000023","PC10-s40000024","PC10-s40000025","PC10-s40000026","PC10-s40000027","PC10-s40000028","PC10-s40000029","PC10-s40000030",
  "PC10-s40000031","PC10-s40000032","PC10-s40000033","PC10-s40000034","PC10-s40000035","PC10-s40000036","PC10-s40000037","PC10-s40000038",
  "PC10-s40000039","PC10-s40000040","PC10-s40000041","PC10-s40000042","PC10-s40000043","PC10-s40000044","PC10-s40000045","PC10-s40000046",
  "PC10-s40000047","PC10-s40000048","PC10-s40000049","PC10-s40000050","PC10-s40000051","PC10-s40000052","PC10-s40000053","PC10-s40000055",
  "PC10-s40000056","PC10-s40000057","PC10-s40000058","PC10-s40000059","PC10-s40000060","PC10-s40000061","PC10-s40000062","PC10-s40000063",
  "PC10-s40000064","PC10-s40000065","PC10-s40000066","PC10-s40000067","PC10-s40000068","PC10-s40000069","PC10-s40000070","PC10-s40000071",
  "PC10-s40000072","PC10-s40000073","PC10-s40000074","PC10-s40000075","PC10-s40000076","PC10-s40000077","PC10-s40000078","PC10-s40000080",
  "PC10-s40000081","PC10-s40000082","PC10-s40000083","PC10-s40000084","PC10-s40000085","PC10-s40000086","PC10-s40000087","PC10-s40000088",
  "PC10-s40000089","PC10-s40000090","PC10-s40000091","PC10-s40000092","PC10-s40000093","PC10-s40000094","PC10-s40000095","PC10-s40000096",
  "PC10-s40000097","PC10-s40000099","PC10-s40000100","PC10-s40000101","PC10-s40000102","PC10-s40000103","PC10-s40000104","PC10-s40000105",
  "PC10-s40000106","PC10-s40000107","PC10-s40000108","PC10-s40000110","PC10-s40000111","PC10-s40000112","PC10-s40000113","PC10-s40000114",
  "PC10-s40000115","PC10-s40000116","PC10-s40000117","PC10-s40000118","PC10-s40000119","PC10-s40000120","PC10-s40000121","PC10-s40000122",
  "PC10-s40000123","PC10-s40000124","PC10-s40000125","PC10-s40000126","PC10-s40000129","PC10-s40000130","PC10-s40000131","PC10-s40000132",
  "PC10-s40000133","PC10-s40000134","PC10-s40000135","PC10-s40000136","PC10-s40000137","PC10-s40000138","PC10-s40000139","PC10-s40000140",
  "PC10-s40000141","PC10-s40000142","PC10-s40000143","PC10-s40000144","PC10-s40000145","PC10-s40000146","PC10-s40000147","PC10-s40000148",
  "PC10-s40000149","PC10-s40000150","PC10-s40000152","PC10-s40000153","PC10-s40000154","PC10-s40000155","PC10-s40000156","PC10-s40000157",
  "PC10-s40000158","PC10-s40000159","PC10-s40000160","PC10-s40000161","PC10-s40000162","PC10-s40000163","PC10-s40000164","PC10-s40000165",
  "PC10-s40000166","PC10-s40000167","PC10-s40000168","PC10-s40000169","PC10-s40000170","PC10-s40000171","PC10-s40000172","PC10-s40000173",
  "PC10-s40000174","PC10-s40000175","PC10-s40000176","PC10-s40000177","PC10-s40000178","PC10-s40000179","PC10-s40000181","PC10-s40000183",
  "PC10-s40000184","PC10-s40000185","PC10-s40000186","PC10-s40000187","PC10-s40000188","PC10-s40000189","PC10-s40000190","PC10-s40000191",
  "PC10-s40000192","PC10-s40000193","PC10-s40000194","PC10-s40000195","PC10-s40000196","PC10-s40000197","PC10-s40000198","PC10-s40000199"]'::jsonb;
 pp_scenarios jsonb; pp_models jsonb;
 known text:=quote_literal(original)||','||quote_literal(public_v2)||','||quote_literal(bounded_v3)||','||quote_literal(gate0)||','||quote_literal(icp_frontier)||','||quote_literal(gtm_gate0)||','||quote_literal(gtm_sonnet_full)||','||quote_literal(gate0_v2)||','||quote_literal(gtm_gate0_v2)||','||quote_literal(gtm_sonnet_v2)||','||quote_literal(gate0_v3)||','||quote_literal(ranked_sol_sonnet)||','||quote_literal(gtm_sol_sonnet)||','||quote_literal(gtm_open27b)||','||quote_literal(submit_checks)||','||quote_literal(gate0_v4)||','||quote_literal(ranked_open27b)||','||quote_literal(gtm_kimi_mistral)||','||quote_literal(gate0_v5)||','||quote_literal(ranked_qwen_sol)||','||quote_literal(gtm_opus_sol)||','||quote_literal(ranked_mini_qwen)||','||quote_literal(gtm_nemotron_flash)||','||quote_literal(gtm_small_mini)||','||quote_literal(ranked_mini_qwen_v2)||','||quote_literal(ranked_kimi_flash)||','||quote_literal(ranked_small_nemotron)||','||quote_literal(icp_open_qk)||','||quote_literal(icp_small_flash)||','||quote_literal(ranked_mini_qwen_v3)||','||quote_literal(ranked_kimi_flash_v2)||','||quote_literal(ranked_small_nemotron_v2)||','||quote_literal(submit_checks_v2)||','||quote_literal(ranked_mini_qwen_v4)||','||quote_literal(ranked_kimi_flash_v3)||','||quote_literal(ranked_small_nemotron_v3)||','||quote_literal(gtm_mini_luna)||','||quote_literal(gtm_mini_off_luna)||','||quote_literal(submit_checks_v3)||','||quote_literal(ranked_mini_qwen_v5)||','||quote_literal(icp_mini_luna)||','||quote_literal(ranked_mini_luna)||','||quote_literal(qwen_submit_checks)||','||quote_literal(p_panel_price_check)||','||quote_literal(email_mini)||','||quote_literal(email_kimi)||','||quote_literal(email_mistral)||','||quote_literal(email_flash)||','||quote_literal(email_luna)||','||quote_literal(email_sol);
 marker text:=known||')';
 extended text:=known||','||quote_literal(p_panel_remainder)||')';
 claim_fn regprocedure:='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
 dispatch_fn regprocedure:='public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure;
 consume_fn regprocedure:='public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure;
 guard_fn regprocedure:='public.collection_evaluation_job_guard_v1()'::regprocedure;
 f regprocedure; body text; attrs jsonb; expected integer; old_text text; new_text text;
 old_dispatch text; new_dispatch text;
BEGIN
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters WHERE batch_id=email_sol)
 THEN RAISE EXCEPTION 'migration 922 requires migration 911'; END IF;

 SELECT jsonb_agg(pp_units->(slot/2) ORDER BY slot),
        jsonb_agg(CASE WHEN slot%2=0 THEN sonnet ELSE mini END ORDER BY slot)
 INTO pp_scenarios,pp_models FROM generate_series(0,1519) slots(slot);
 IF jsonb_array_length(pp_units)<>760 OR jsonb_array_length(pp_scenarios)<>1520
    OR (SELECT count(DISTINCT u) FROM jsonb_array_elements_text(pp_units) u)<>760
    OR EXISTS (SELECT FROM public.collection_batches b, jsonb_array_elements_text(pp_units) u
               WHERE b.batch_id=p_panel_price_check AND b.scenario_ids ? u)
 THEN RAISE EXCEPTION 'p-panel remainder units differ'; END IF;

 INSERT INTO public.collection_evaluation_rosters(batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
 VALUES(p_panel_remainder,'evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_evaluation_rosters r WHERE r.batch_id=p_panel_remainder
    AND (r.namespace,r.purpose,r.route_map,r.slot_caps,r.canary_slots,r.max_unique_requests)=
        ('evaluation','evaluation_chat_v1',pp_routes,pp_caps,ARRAY[0,1],64))
 THEN RAISE EXCEPTION 'p-panel remainder evaluation roster conflict'; END IF;

 INSERT INTO public.collection_batches(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
 VALUES(p_panel_remainder,'live',poet_commit,pp_scenarios,pp_models,pp_prices,pp_caps,terms) ON CONFLICT (batch_id) DO NOTHING;
 IF NOT EXISTS (SELECT FROM public.collection_batches r WHERE r.batch_id=p_panel_remainder
    AND (r.mode,r.harness_commit,r.scenario_ids,r.models,r.prices,r.budgets,r.experiment_terms_hash)=
        ('live',poet_commit,pp_scenarios,pp_models,pp_prices,pp_caps,terms))
 THEN RAISE EXCEPTION 'p-panel remainder batch conflict'; END IF;

 FOR f,expected IN SELECT * FROM (VALUES
  (claim_fn,1),
  ('public.collection_verified_generator_bill_v1(uuid)'::regprocedure,1),
  ('public.collection_reward_job_guard_v1()'::regprocedure,2),
  ('public.collection_evaluation_release_v1(text)'::regprocedure,2),
  ('public.collection_held_evaluation_draws_v1()'::regprocedure,1)
 ) AS targets(fn,n) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF cardinality(string_to_array(body,extended))=expected+1 AND strpos(body,marker)=0 THEN CONTINUE; END IF;
  IF cardinality(string_to_array(body,marker))<>expected+1 OR strpos(body,p_panel_remainder)>0
   THEN RAISE EXCEPTION 'unexpected evaluation predicates in %',f; END IF;
  EXECUTE replace(body,marker,extended);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 -- The remainder is multi-turn like the price check: 1,520 slots keep the roster's 64 requests.
 FOR f,old_text,new_text,expected IN SELECT * FROM (VALUES
  (guard_fn,'total NOT IN (72,80,96,160,200,600)','total NOT IN (72,80,96,160,200,600,1520)',1),
  (consume_fn,'total NOT IN (72,80,96,160,200,600)','total NOT IN (72,80,96,160,200,600,1520)',1)
 ) AS sizes(fn,o,n,c) LOOP
  SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
  FROM pg_proc p WHERE p.oid=f AND p.proowner='lab_arena_owner'::regrole;
  IF strpos(body,new_text)>0 AND strpos(body,old_text)=0 THEN CONTINUE; END IF;
  IF cardinality(string_to_array(body,old_text))<>expected+1 OR strpos(body,new_text)>0 THEN
   RAISE EXCEPTION 'unexpected evaluation roster sizes in %',f;
  END IF;
  EXECUTE replace(body,old_text,new_text);
  IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=f) IS DISTINCT FROM attrs
   THEN RAISE EXCEPTION 'evaluation function privileges changed in %',f; END IF;
 END LOOP;

 SELECT pg_get_functiondef(p.oid),to_jsonb(p)-'prosrc' INTO STRICT body,attrs
 FROM pg_proc p WHERE p.oid=dispatch_fn AND p.proowner='lab_arena_owner'::regrole;
 old_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet_full,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5,ranked_mini_qwen,gtm_small_mini,ranked_mini_qwen_v2,ranked_mini_qwen_v3,submit_checks_v2,ranked_mini_qwen_v4,gtm_mini_luna,gtm_mini_off_luna,submit_checks_v3,ranked_mini_qwen_v5,icp_mini_luna,ranked_mini_luna,p_panel_price_check,email_mini);
 new_dispatch:=format('(p_model=%L AND p_route=''primeintellect/flex'' AND j.batch_id NOT IN (%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L,%L))',mini,gate0,gtm_gate0,gtm_sonnet_full,gate0_v2,gtm_gate0_v2,gtm_sonnet_v2,gate0_v3,submit_checks,gate0_v4,gate0_v5,ranked_mini_qwen,gtm_small_mini,ranked_mini_qwen_v2,ranked_mini_qwen_v3,submit_checks_v2,ranked_mini_qwen_v4,gtm_mini_luna,gtm_mini_off_luna,submit_checks_v3,ranked_mini_qwen_v5,icp_mini_luna,ranked_mini_luna,p_panel_price_check,email_mini,p_panel_remainder);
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
 IF strpos(body,p_panel_remainder)=0 THEN
  IF strpos(body,email_sol)=0 THEN RAISE EXCEPTION 'unexpected synthetic key scope predecessor'; END IF;
  ALTER TABLE public.collection_jobs DROP CONSTRAINT collection_synthetic_key_scope;
  EXECUTE format($c$ALTER TABLE public.collection_jobs ADD CONSTRAINT collection_synthetic_key_scope CHECK ((%s)
    OR (batch_id=%L AND mode='live' AND slot BETWEEN 0 AND 1519 AND scenario_id ~ '^(PH8|PBR|PC9|PC10)-s[1-9][0-9]{0,7}$'
        AND model=CASE WHEN slot%%2=0 THEN %L ELSE %L END AND budget_microusd=CASE WHEN slot%%2=0 THEN 3890000 ELSE 150000 END
        AND deepline_key_id IS NULL AND reward_rate_bps IS NOT DISTINCT FROM 13000)) NOT VALID$c$,
    body,p_panel_remainder,sonnet,mini);
 END IF;

 IF to_regclass('arena_ops.approved_scopes') IS NOT NULL THEN
  INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES
   ('1ec2eccbcc794290c798a22ef7d3e4f7456e3ceefe0877ce0a1653b4651cdb45',
    'SN71 P-panel component gap remainder Sonnet-5.5+Inkling-2-Mini canary (2 slots, PH8-s40000000)',2,4040000),
   ('ffd5386d91b1d7b7211584d34144f1fb3732d4a6c4a50fdf63fd35a7eb0d0497',
    'SN71 P-panel component gap remainder Sonnet-5.5+Inkling-2-Mini remainder (1518 slots, 759 units)',1518,3066360000)
  ON CONFLICT (scope_sha256) DO NOTHING;

  IF (SELECT count(*) FROM arena_ops.approved_scopes
      WHERE enabled AND (scope_sha256,slot_count,max_spend_microusd) IN (
        ('1ec2eccbcc794290c798a22ef7d3e4f7456e3ceefe0877ce0a1653b4651cdb45',2,4040000::bigint),
        ('ffd5386d91b1d7b7211584d34144f1fb3732d4a6c4a50fdf63fd35a7eb0d0497',1518,3066360000::bigint)))
     <> 2 THEN
   RAISE EXCEPTION 'approved 922 evaluation scopes differ';
  END IF;
 END IF;
END $register$;

CREATE OR REPLACE FUNCTION public.collection_consume_evaluation_request_v2(
 p_job uuid,p_lease text,p_request text,p_hash text,p_envelope_hash text,p_hotkey text,
 p_model text,p_route text,p_minimum bigint,p_boot uuid,p_scenario text,
 p_previous_transcript_prefix_sha256 text,p_previous_assistant_content_sha256 text)
RETURNS jsonb LANGUAGE sql VOLATILE SECURITY DEFINER SET search_path=pg_catalog AS $$
 SELECT public.collection_consume_evaluation_request_v1(p_job,p_lease,p_request,p_hash,
   p_envelope_hash,p_hotkey,p_model,p_route,p_minimum,p_boot,j.batch_id,p_scenario,
   p_previous_transcript_prefix_sha256,p_previous_assistant_content_sha256)
 FROM public.collection_jobs j WHERE j.job_id=p_job AND j.batch_id IN (
   'pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa',
   'pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd',
   'pool-09d8abb1e7b7b63d53acc95b7c56e10da53e1ab836547923ce038114fcf16611',
   'pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96',
   'pool-ac42127c05a854210484e62f7191e4157fb286076716d6eeee69fdb59c985d75',
   'pool-1f23a6d306fc6da1982559c632ca3139c6b741192a09f96c890e1e398d2b61df',
   'pool-c248c10dfb5d95b2232f672659bf8009fe590a202bc3c36956e7e00ef289349d',
   'pool-cb3d63271ff1eea7085878da00bb391f541b70974d1fe76f7ccd0405a9b60fa9',
   'pool-e029aae0095f09abd5b45166f618735a12b6b8b4051d96a2a0bbddbd0a505d7e',
   'pool-0bc9f3454afd94cfd87f0c9451588c574898ed5d46446e1d7cda6a1bcd688d48',
   'pool-0fe37a6f2608c07ed25a9c32ac9ba286ef9566d183cf5f78c9c15ae7b9f72c43',
   'pool-879940d5f045db2df1ff9227bf5bec13e8046b26691cc5b398ac92556631a6f6',
   'pool-fa9c7b002b5dff1b51c6df13b0c264cedda16103a8c938e1f2ee9eaaa5ef0415',
   'pool-8885bb585508c15cb30333027e7022b7271baa064125f70a5c9e9b939b465f2f',
   'pool-79ede39b650e8d3d7eab18a9fdadaaf788b14c35216ad916f644afda44724234',
   'pool-7372ef85eb63447f9eb9193557de089e45615dd7d56e4a71c4847b36f8a20333',
   'pool-c277713e8d771f3d9e85b9a46803c5fed0dd253ad596539ebbe60d3c703edf3b',
   'pool-85db70d1bfb3bc982993dd1b2d851f0e3f3d3aa61cfc5ae8102c62ad09d6dfe8',
   'pool-945962594a38a22e6f8bb255d00cf42c62aaa1ac9d5ac011d973b638639f8d2d',
   'pool-8e4bd225a376b4cceba502637e8e104c484153a836b4075b2aab6d301889b5ff',
   'pool-7531b48ce0e6e73e21aede6fcadbb7cc767ef90c2f1cb7ee9fcc51847e0883f5',
   'pool-558c992bbb73adeece5e3635909034390f4d884b62943175be25240ac13db9a6',
   'pool-d2fd638bc2f7fdbc4c8b836e1da7eba1068a9338fba96753b38fa9fb771597b0',
   'pool-ea99822650e3a11c8d2b7ed44a0d2194cfba2f0ed9218cc5401141b62d1eb33e',
   'pool-3a70221c43c6f17afa3409fd67438262dd52dba628846e25ea517713f6f033ee',
   'pool-d236d347d9037313586578a6f3d121e2665befb4ab740775bbf8d56def1bb20a',
   'pool-902e532b4b96a676f60286438a88705143121a49542ecea2ba9eee9ae279730b',
   'pool-68678c396849f25169ca4c925a519a75735da0d71d31634e6d4ab16a1112fb08',
   'pool-f24367a961d0d8bfd796cd3f9658bfdcffba0855432740cb210bb21b5535b7c8',
   'pool-2219de1e8ef1b6d279011be9a3ca41c3cba020079969443bab322f97f93c6748',
   'pool-8756a21a912daebcff87061d1a5bf66b85c225e7157a990d9be9f6c76959246e',
   'pool-a0599b154360bbcf83801e5e77724d8f91f4850a85cd1576b55e0ed1d3e57945',
   'pool-eecc3652f1b9e6b13dcae3d9621c7c5c98cd6ebd1588d52e7dba8eb8f2f2400c',
   'pool-ade865f1c0c30f5375f96c41224b114085a360d08485cd562f6f0258de3dcc04',
   'pool-7d5a00261af76a0f2d5fc9d7e9ba6770a9c0d10e5d8ec8d3fc0e144504e98c26',
   'pool-4c21987dc38a55826ff28a80b4f1ab50bf26a5c2d1afba64d6de61c3fba4a640',
   'pool-d4c341533a85e6ead5bcf9f49288e5183638bdf363f1fd3d1f4043c0557371fb',
   'pool-0a56f3dab21db42cf5e9e5cee26980dd7d75daad8ab895d3dc8565201cb84ca3',
   'pool-9adfd9ff37eb61ce071251137d1c0459d8759b12589e1c047158c447c35f9e13',
   'pool-6cfde0685cd7619321e069ca4aaa9af1b3a925bd8c08369fba34978f616b780d',
   'pool-88a760d9767a3c4bdfa138934bb45a0686033b40476d3d3ef08ea9c362b8843c',
   'pool-c9a95baecf6bafb4073e73ae5e41685f9d577ccc21c8d1b34f819abfeeeee411',
   'pool-959c74246bae25664e7bd492daa512059339e1fed3fc6c563a5d3f70114fb721',
   'pool-05fada4d3bb1c354c2da553c52fbecd9934ef6dc89f8b07a0f599fb49e55b648',
   'pool-7c66c7cfc67336663eb7595e9ed78bc7fa06423b1b76293692bdb21c038995d8',
   'pool-e7594d5dae8e3b3bb106d9de79a4ee2ed9eb872ea3e9000b2168b2d781be0be8',
   'pool-2340ce2dc85676ef5b665576145191d9221e50657a4d8feed55425fe12d9ac8a',
   'pool-50646742adb42306a426d1dbc008bfe72f036f59b9c9e9a35cd5fca8a6070721',
   'pool-3b82e91511b113d6ff9db044f4884881830ea486571969be08ba820db07d7bb9',
   'pool-04db66531b1318264cea04c6e40f14500b43436efb488b12d224803a1511397b')
   -- Reasoning-off Mini jobs take only the frozen reasoning-off request, which the gateway
   -- binds to their batch through v1; the default Mini request may not reach them here.
   AND NOT (j.batch_id='pool-d4c341533a85e6ead5bcf9f49288e5183638bdf363f1fd3d1f4043c0557371fb' AND p_model='thinkingmachines/inkling-2-mini')
$$;
ALTER FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) OWNER TO lab_arena_owner;
REVOKE ALL ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)
 FROM PUBLIC,anon,authenticated,service_role;
GRANT EXECUTE ON FUNCTION public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text) TO lab_arena_service;

DO $restore_acl$
DECLARE state record;
BEGIN
 SELECT * INTO STRICT state FROM eval_922_acl;
 IF NOT state.had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
 IF (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM state.nspacl THEN
   RAISE EXCEPTION 'public schema privileges changed';
 END IF;
END $restore_acl$;
NOTIFY pgrst,'reload schema';
COMMIT;
ALTER TABLE public.collection_jobs VALIDATE CONSTRAINT collection_synthetic_key_scope;
