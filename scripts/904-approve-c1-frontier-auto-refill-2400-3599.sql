-- Approve the next 48 fresh, untouched current-revision C1 base frontier windows as
-- owner opt-in auto-refill reserves (ordinals 2400-3599, 134,400 draws, 13,728.00 USD
-- of original caps). The 876 reserves (ordinals 1200-2399) are all selected, so no
-- registered window remains and the gateway watcher raises its runway alert.
--
-- Same recipe as 876: prepare-v3 C1 --recommended-caps --repeats 8 --followups on
-- P7-P10 at the current sandbox revisions, and the same cells: Kimi K3.1 Pro,
-- Qwen 3.8 and DeepSeek V4 Pro on P7-P10, plus Mistral Large 4 on P7/P10. 876 chose
-- these cells for at least 90% acceptance; per-cell rates were not re-read here. Its
-- finished jobs were 97.3% accepted (82,832 of 85,098; 55 more were still running).
-- The packs are staged in the collection gateway's offers directory and the private
-- receipts are in its research-receipts directory; the owner registers each exact
-- receipt with arena_ops.register_auto_refill_reserve_v1 (875) after this migration.
-- collection_auto_refill_v1 selects one window at a time, only when first-priority
-- supply falls below the operator visit's target. Correction windows (878) still go
-- first. Signed caps, the epoch governor, rewards, grading and payment are unchanged.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';

DO $reserve_preflight$
BEGIN
  IF to_regclass('arena_ops.approved_scopes') IS NULL
     OR to_regclass('public.collection_selected_slots') IS NULL
     OR to_regprocedure('public.collection_auto_refill_v1()') IS NULL
     OR to_regprocedure('arena_ops.register_auto_refill_reserve_v1(text)') IS NULL THEN
    RAISE EXCEPTION 'auto-refill prerequisites are missing';
  END IF;
END
$reserve_preflight$;

-- The queue operator's apply lock.
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

INSERT INTO arena_ops.approved_scopes
  (scope_sha256,purpose,slot_count,max_spend_microusd)
VALUES
  ('2437b4e3a9d6633ddd9c2245581cfb79df65b7877e7d89ce0c3facf3352273b7',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2400-2425 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2912,297440000),
  ('e2236a49698bfbe294953abfc8f0685cab6c628241b6eaf08d3b98bf80fc660a',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2426-2450 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('a1ae724a3ffcb067ef23926e2430b8879f1964843693d7a81a7df33ec216bd79',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2451-2475 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('9f1b08c737c05f83ee38fe8be783cf723c2faaab3a3041d3ea21522630803e17',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2476-2500 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('8e0ea6b7fdf4dfec30bdc863d4173008b025c22e01f7459fc9e33044d55a0df1',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2501-2525 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('edbea1a3c1f03236dd271179ecfc8711391d3b8012bbf87db3771571c090ecf6',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2526-2550 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('f7b0e290df659180cce5cd41b5c0103c652896bd9d8dc7ccaa85376dfe6cd814',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2551-2575 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('0101dafb1e02d12ce696121d7505761d8324d7f16b5a81c36aaf28bad342702f',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2576-2600 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('79c65585c4fb538e72f7e52d701983f1ce1a80e11f14dc2f834e9946c35c8738',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2601-2625 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('4a6fba1ad79fb37d7ec5174a7203ddcf6674e27f9f7a03c7f44eafb25061b8e3',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2626-2650 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('eed0551f72a102d58d7e73cc231cdb31b3ab169b17f25a1de94e4ec108a92082',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2651-2675 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('63d29708f5da1c43fab6a7d75686a21b395266dbdfd3d2e2cd67839a74b03377',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2676-2700 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('e74530d3a41ec3bad355c84233a5ec2d61605be1efbe9bb46f8c3fb0ee3af935',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2701-2725 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('d36ae95dd5a90fb98af72cf8a64e15c8a8f6f712d7c79ed1e7c6d59995a784d1',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2726-2750 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('91bb2845bcf90f90cad71218ab8b0735351464a5a6b85187c5619dad2e5bd10e',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2751-2775 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('bd18eb6536c270f0c5d42bb6477bc7692d63c413ec30a7ea34dca917e898b58d',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2776-2800 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('c2d3784eefbc694be2caf97551ee23398cd2ad194893901333f46f51b83a0235',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2801-2825 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('41ca6671f03a833882410c2f873f249094eebc295406fc3065591e0d371c9fee',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2826-2850 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('bca04cd729311d790b7d4a558c7119d17ab247bc620b4a36bcdcd6e1f01aaa6a',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2851-2875 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('4d890a7a9f3f3d8011ed46688c2ac7183f265853f82306c5f98382c0b5d64b65',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2876-2900 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('7d1c5bcf6afec44b3365e57734149469149ed71a0d48f6ae18324f6d78d25d84',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2901-2925 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('07d1875d3a5ea4b790ded6cc61fa95f4ed6e7c974eb93580b0576ba5463c6019',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2926-2950 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('d5b418325f6b88672b91b6bf668743b071711624b343500c456805754fa4bc23',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2951-2975 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('28026b4981455b6b88fe7ac1ae52c1ef0e6526be5f800aae589757b77e9da9a1',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2976-3000 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('720ab6009d18ddd8004ae6536fc8953f76f2400454872a877e51456a492e25a7',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3001-3025 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('e3891c85f8456647daca8184cebe70f4639eb776f7a1f37d8e6f916af9355e50',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3026-3050 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('79740a955b37396fa21eee154e69ee70bfe2cd8ff54977feb0c91a18754c6573',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3051-3075 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('078edff9d79a8045bc250ab5d5c357d6a377e3a76f7f9a05f04f6869875dd606',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3076-3100 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('d7f030e823506d12af5472a9b9549fed4043a67ad68d2e816aa226841c5a4f13',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3101-3125 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('0f6a8ffb442692d38e07fbb07c7809e6626d3cb31c93fdbc5e7f13819023d7c3',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3126-3150 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('db143964bb9e1b3fed7b007efad6add0f46bfc78ac40432c8929588922930e6e',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3151-3175 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('6183491269a17071d266ba327c27971fd26046b7d22b52afaebb11de980c9ab8',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3176-3200 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('bf3d86b5a5c53ab625482ced199e257cf636e4bdf1f7683773269602dd920d14',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3201-3225 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('8da128293ffb00501b774c1c485b87aed0feb738805912128374acdac98a59c9',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3226-3250 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('452dcb70bd69363fa4e9f8bcb4b7bf42acdc4a73efac8168329e6d18ad829c59',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3251-3275 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('987cef26c0b46790b3ca024c7252299181d7b1d5a1fa9bc08c5e10619985a7be',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3276-3300 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('12f6a55b95291c2c5860a6a6b6287ce234b21594fe7871a02ec095bf66c3da43',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3301-3325 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('d44fea54ca3238d3c2c31d7bc0dc006ebdcb6b488607241c35576686015d4a4e',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3326-3350 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('32423884e95ea5ff1e16977566ed5d9fe2534ac9b61f23984827cc9c08bc69ca',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3351-3375 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('961570d058def03ce43bb948b888469f67288eb8c6d5a869895e17c82b30f576',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3376-3400 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('5a71f213aa5cb76410dd4ef3579f26eb8f4d96d7d3d560dcb7fc0308cf0da8c9',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3401-3425 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('1f141fe62429732cc9283f8851a47b94a63995cf78705817d91e391de2b9db15',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3426-3450 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('19b587d7a9e6d6df0d963fb3785399c64f41804f48d22747553c0ec9168590be',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3451-3475 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('e595aad5279d19904b1fc684317f8f909418c6c1857f54706f134883832e9d3d',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3476-3500 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('98b7309a3c2de6a2c3e21bc52d57831838d1b15c3cc23e4af03f71b2b8225677',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3501-3525 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('7227e3086403bfbc4e7c26c02ef88370a6984261d6f8fe65b2edf87da1b95306',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3526-3550 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('409c4f3ca927b7779777b246d478f643a32b3359aa8bd5285a64ba829c4f1154',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3551-3575 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2800,286000000),
  ('6f0a4ce0c3bb18bcfde3e284558324101d7840de8c6ee2cd9320425e59b48bd9',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 3576-3599 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; 876 cells, at least 90% accepted then',
   2688,274560000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE enabled AND purpose LIKE 'auto-refill:%'
         AND (scope_sha256,slot_count,max_spend_microusd) IN (
         ('2437b4e3a9d6633ddd9c2245581cfb79df65b7877e7d89ce0c3facf3352273b7',2912,297440000::bigint),
         ('e2236a49698bfbe294953abfc8f0685cab6c628241b6eaf08d3b98bf80fc660a',2800,286000000::bigint),
         ('a1ae724a3ffcb067ef23926e2430b8879f1964843693d7a81a7df33ec216bd79',2800,286000000::bigint),
         ('9f1b08c737c05f83ee38fe8be783cf723c2faaab3a3041d3ea21522630803e17',2800,286000000::bigint),
         ('8e0ea6b7fdf4dfec30bdc863d4173008b025c22e01f7459fc9e33044d55a0df1',2800,286000000::bigint),
         ('edbea1a3c1f03236dd271179ecfc8711391d3b8012bbf87db3771571c090ecf6',2800,286000000::bigint),
         ('f7b0e290df659180cce5cd41b5c0103c652896bd9d8dc7ccaa85376dfe6cd814',2800,286000000::bigint),
         ('0101dafb1e02d12ce696121d7505761d8324d7f16b5a81c36aaf28bad342702f',2800,286000000::bigint),
         ('79c65585c4fb538e72f7e52d701983f1ce1a80e11f14dc2f834e9946c35c8738',2800,286000000::bigint),
         ('4a6fba1ad79fb37d7ec5174a7203ddcf6674e27f9f7a03c7f44eafb25061b8e3',2800,286000000::bigint),
         ('eed0551f72a102d58d7e73cc231cdb31b3ab169b17f25a1de94e4ec108a92082',2800,286000000::bigint),
         ('63d29708f5da1c43fab6a7d75686a21b395266dbdfd3d2e2cd67839a74b03377',2800,286000000::bigint),
         ('e74530d3a41ec3bad355c84233a5ec2d61605be1efbe9bb46f8c3fb0ee3af935',2800,286000000::bigint),
         ('d36ae95dd5a90fb98af72cf8a64e15c8a8f6f712d7c79ed1e7c6d59995a784d1',2800,286000000::bigint),
         ('91bb2845bcf90f90cad71218ab8b0735351464a5a6b85187c5619dad2e5bd10e',2800,286000000::bigint),
         ('bd18eb6536c270f0c5d42bb6477bc7692d63c413ec30a7ea34dca917e898b58d',2800,286000000::bigint),
         ('c2d3784eefbc694be2caf97551ee23398cd2ad194893901333f46f51b83a0235',2800,286000000::bigint),
         ('41ca6671f03a833882410c2f873f249094eebc295406fc3065591e0d371c9fee',2800,286000000::bigint),
         ('bca04cd729311d790b7d4a558c7119d17ab247bc620b4a36bcdcd6e1f01aaa6a',2800,286000000::bigint),
         ('4d890a7a9f3f3d8011ed46688c2ac7183f265853f82306c5f98382c0b5d64b65',2800,286000000::bigint),
         ('7d1c5bcf6afec44b3365e57734149469149ed71a0d48f6ae18324f6d78d25d84',2800,286000000::bigint),
         ('07d1875d3a5ea4b790ded6cc61fa95f4ed6e7c974eb93580b0576ba5463c6019',2800,286000000::bigint),
         ('d5b418325f6b88672b91b6bf668743b071711624b343500c456805754fa4bc23',2800,286000000::bigint),
         ('28026b4981455b6b88fe7ac1ae52c1ef0e6526be5f800aae589757b77e9da9a1',2800,286000000::bigint),
         ('720ab6009d18ddd8004ae6536fc8953f76f2400454872a877e51456a492e25a7',2800,286000000::bigint),
         ('e3891c85f8456647daca8184cebe70f4639eb776f7a1f37d8e6f916af9355e50',2800,286000000::bigint),
         ('79740a955b37396fa21eee154e69ee70bfe2cd8ff54977feb0c91a18754c6573',2800,286000000::bigint),
         ('078edff9d79a8045bc250ab5d5c357d6a377e3a76f7f9a05f04f6869875dd606',2800,286000000::bigint),
         ('d7f030e823506d12af5472a9b9549fed4043a67ad68d2e816aa226841c5a4f13',2800,286000000::bigint),
         ('0f6a8ffb442692d38e07fbb07c7809e6626d3cb31c93fdbc5e7f13819023d7c3',2800,286000000::bigint),
         ('db143964bb9e1b3fed7b007efad6add0f46bfc78ac40432c8929588922930e6e',2800,286000000::bigint),
         ('6183491269a17071d266ba327c27971fd26046b7d22b52afaebb11de980c9ab8',2800,286000000::bigint),
         ('bf3d86b5a5c53ab625482ced199e257cf636e4bdf1f7683773269602dd920d14',2800,286000000::bigint),
         ('8da128293ffb00501b774c1c485b87aed0feb738805912128374acdac98a59c9',2800,286000000::bigint),
         ('452dcb70bd69363fa4e9f8bcb4b7bf42acdc4a73efac8168329e6d18ad829c59',2800,286000000::bigint),
         ('987cef26c0b46790b3ca024c7252299181d7b1d5a1fa9bc08c5e10619985a7be',2800,286000000::bigint),
         ('12f6a55b95291c2c5860a6a6b6287ce234b21594fe7871a02ec095bf66c3da43',2800,286000000::bigint),
         ('d44fea54ca3238d3c2c31d7bc0dc006ebdcb6b488607241c35576686015d4a4e',2800,286000000::bigint),
         ('32423884e95ea5ff1e16977566ed5d9fe2534ac9b61f23984827cc9c08bc69ca',2800,286000000::bigint),
         ('961570d058def03ce43bb948b888469f67288eb8c6d5a869895e17c82b30f576',2800,286000000::bigint),
         ('5a71f213aa5cb76410dd4ef3579f26eb8f4d96d7d3d560dcb7fc0308cf0da8c9',2800,286000000::bigint),
         ('1f141fe62429732cc9283f8851a47b94a63995cf78705817d91e391de2b9db15',2800,286000000::bigint),
         ('19b587d7a9e6d6df0d963fb3785399c64f41804f48d22747553c0ec9168590be',2800,286000000::bigint),
         ('e595aad5279d19904b1fc684317f8f909418c6c1857f54706f134883832e9d3d',2800,286000000::bigint),
         ('98b7309a3c2de6a2c3e21bc52d57831838d1b15c3cc23e4af03f71b2b8225677',2800,286000000::bigint),
         ('7227e3086403bfbc4e7c26c02ef88370a6984261d6f8fe65b2edf87da1b95306',2800,286000000::bigint),
         ('409c4f3ca927b7779777b246d478f643a32b3359aa8bd5285a64ba829c4f1154',2800,286000000::bigint),
         ('6f0a4ce0c3bb18bcfde3e284558324101d7840de8c6ee2cd9320425e59b48bd9',2688,274560000::bigint)))
     <> 48 THEN
    RAISE EXCEPTION 'approved auto-refill reserves differ';
  END IF;
END
$reserve_check$;
COMMIT;
