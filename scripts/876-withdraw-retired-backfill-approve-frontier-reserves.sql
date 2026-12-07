-- Two corrections to the restricted collection queue.
--
-- 1. The Dec 7 frontier backfill (874) selected 6,495 first-priority draws in 41
--    P9/P10 packs frozen on a retired sandbox revision. Workers skip retired
--    programs and the governed claim refuses them (775), so these draws can never
--    run. They hid queue exhaustion from the refill estimate and left 256 lanes
--    idle. Withdraw exactly those unissued draws. No other rank, pack or draw changes.
-- 2. Approve 48 fresh, untouched current-revision C1 base frontier windows as
--    owner opt-in auto-refill reserves (ordinals 1200-2399, 134,400 draws,
--    13,728.00 USD of original caps). Only cells with at least 90%
--    historical acceptance are included, so P8/P9 omit Mistral Large 4. The private
--    receipts stay in the collection gateway's research-receipts directory; the owner
--    registers each exact receipt with arena_ops.register_auto_refill_reserve_v1 (875)
--    after this migration. collection_auto_refill_v1 selects one window at a time,
--    only when first-priority supply falls below the operator visit's target.
--    Signed caps, the epoch governor, 1.30x rewards, grading and payment are unchanged.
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

DO $withdraw_retired$
DECLARE
  retired constant text[] := ARRAY[
    'pool-03c1c6cf15935e67073d7afd9227a09372cb8586c35f013f1da4b3ff8f65207f',
    'pool-063f984dadcd867e293279fb8e605e0ed35ddd2fca2bb425e7db02bb838727a5',
    'pool-0648777221c7db13c8208ae84946df1ca26a762cb340052cbfc854e218ff648f',
    'pool-0e18d00d7b916a7233edd59284bafb535684f3ae60ba98648a2e46a0e5ea54c6',
    'pool-1115b8680fae0c7db1c3d1958016cee1ceb1962ac16ed009552f804c41838c5f',
    'pool-1aaee25460c5477e346f6e9fa105ab9a907bbd0033e9876dcdedbaed98da290a',
    'pool-1bbf717ef661b2ec734dd431cba8ca1094bc09abfa898d01e43dd5cbe8b02087',
    'pool-20a9c2c40d6a8cbf1de40149dcb07dcda75a4f2c1373c88782b50568a6ffd261',
    'pool-20f9c1fb2f7d4c303fb6b34d9398c54d29fe04936289bf21d20412a7a57f6c20',
    'pool-24f0fd5b88babb445a865bd85aca6e626ddaa8527b694acc853e4d269509fb41',
    'pool-25cb5017476d88609e303af2cffbab78e22ebfb052ee7c7a9519d04b5df5471b',
    'pool-25d29b47d9b8e6154245167e74326671a4cd9f82b945593d8e76def3cc25fb57',
    'pool-2b85a9db2105db99b44f999a384ac5a8fc6cd9f783201fa0bf0b84efdd5c47e4',
    'pool-2d0e7f3195ae7a3241ae63ebe5e8a1a3b5e275799065cfff6e726b3831139582',
    'pool-30d3c6f6681be6c864a0199516938cf3f4f2c2fef32df87eab8e950994030353',
    'pool-39f64abb9be0db270340743c446e5da2bd9dda12f955d1c40dcbbea9fe0fbdbb',
    'pool-4273824b0a7d5ebc4eec16084cf0d3eed4bcb7ad5a67e9964e18561e7b2d36f2',
    'pool-441f4f6c9a40a591cf7e1eb15c40f017fd700fdde7dfd6b5d0a4a3ddb44309cd',
    'pool-482fb76530997d9b30b325c75a300e185868026264a8f89013fb367e3a2ede31',
    'pool-49ebd112593302f0b778e45c5baee0c8bb7da47e5f7a514c6dac25bf7cb8c208',
    'pool-612d5bc0e92d24c06314670367a018e3e17c4bee507519b9e9756bcc94415ba5',
    'pool-641a6309cd32cacac89a54a4e6dde659b7516637ec951362d0242c4da1873604',
    'pool-6749218e30c606d1ec985c54ed34f3f21a96124e470cf0f6bf5d96a6de0740ff',
    'pool-6a2ce484aaff069cf5bbd94752058c42f115eae6189865594eadb2629407f550',
    'pool-728f90a1f33ad85a6d70fccf02b60648e2419e507c5188477a675a0972571af8',
    'pool-7ae3c3bbbb2cddaba6fa4da9f41ca639e226af336d1d188e9ed2ac188bdaa999',
    'pool-8dce939774e8c32bed138efecca382b92cec112344adb499c16906d79e7754a8',
    'pool-8e46919ed3296a1adbdd657eece2287aef8276b4f5b6c2b20dc2946687674916',
    'pool-90ca5a40d889dfab9075ea9a0506927673b93031a44e753b252b201eedb0b921',
    'pool-9e8cee4a535643234ffe87faea80d240e533fe5f69ddae4e17f197ac9fe84525',
    'pool-a278ba2a33d4439e3507d7be6b134d5c9059f5990e0e0bb4ba59cfd9204acfdc',
    'pool-ab8acfed3fc0cdd0348b863c6c86f2829c097758da9c798a103ead9562c1ae65',
    'pool-b99afd43168e66b68085d4d4245686af35347bf5daa2fd119da5b03afcb22d64',
    'pool-c6a583909a86e18ca630679abb3da7842856a97c49683348d5445a6c57ef26a9',
    'pool-cb10694778387bbc72563d43a2e6cb651025f4de6e6bd49eb9f1ab0b4abdd2c3',
    'pool-cc77cfe5b0cb5d858b65990c62486d0a2d268002bd9a88ea87bb3c02d9308fc2',
    'pool-ce92ef07022561648b1ab4d7e1a786579dabd4dfee8ac5bd6fe87142f8bf28d0',
    'pool-d6a8c659f145d4763abc4ecc2a0e9d1885a0c0b90e67fea1535070a8de8596b2',
    'pool-ddc2b3c6997eb1e314bddb08bf22a31a7c0cf8aa2d2c2b9f4194442ad2a0ca53',
    'pool-ec7b69c94b83a9bcf7fd17cd1563d1d998222e860037ef15e60ba43c42ef4d76',
    'pool-febb379612cfc28cb55f2778ac8734e316428bf861ad35f3e9d839a0c73ec005'];
  removed integer;
BEGIN
  WITH gone AS (
    DELETE FROM public.collection_selected_slots s
     WHERE s.batch_id=ANY(retired) AND s.work_rank=0
       AND NOT EXISTS (SELECT FROM public.collection_jobs j
                        WHERE j.batch_id=s.batch_id AND j.slot=s.slot)
    RETURNING 1)
  SELECT count(*) INTO removed FROM gone;
  IF removed NOT IN (0,6495)
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(retired)) THEN
    RAISE EXCEPTION 'retired backfill selection differs: %',removed;
  END IF;
END
$withdraw_retired$;

INSERT INTO arena_ops.approved_scopes
  (scope_sha256,purpose,slot_count,max_spend_microusd)
VALUES
  ('548e3abb314e26c5b399672649cc5f24689abc0629092fba72f8a6b35f473e34',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1200-1225 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2912,297440000),
  ('ab7244ec05526f6ad5a03056aed0950f7f61f888f71d29cbd0f3afaea4a1b90c',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1226-1250 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('1cd393351302b7df1d39cd31abd1fd3f42de93adb563dec804ce9a16fd972a12',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1251-1275 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('14d8b8c56f04c5ef2f59c743f26ad703a82ede6004c148433ddda4feef303525',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1276-1300 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('16c1e6e0970409866be5638c9dca0ce651510d755e66f6a9e9724b64e66bba5a',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1301-1325 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('600d687f89a3cd1d21c0a34b2a73839bb8349cad323e2e5204cc328d1a3f4127',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1326-1350 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('0149bd37f9a5d2559b2ae239da3e37089921c6a28d01291eb5ff6207ddf8e262',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1351-1375 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('3e6bb197ec799b97ee00f4d73c8bf76e1f92663408e662e298349b0669b12f8e',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1376-1400 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('9beafd8deebf4db74c037c05eedc602b34855ecf100316c2a41e6a03f61ef635',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1401-1425 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('bbed9ef97ab17f934b73ef02bea930afe0cb23d9733ee3c2fbabe7e9eb12e918',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1426-1450 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('76d0c757e9133726915438881ba6c2d87239038700f79553d8b9ec645d5d5d20',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1451-1475 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('a473b3326058399df8ba6f33c21aff0da4cd3c82d362e19e90afc3ff29f4c66c',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1476-1500 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('6194892cd44f8ca89d0f298fb15bfc36bf548ac9f9485021c826188a463653f7',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1501-1525 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('92fff8ee472ca60c06e9a6f8b4c2c345db55af9a00f3e981a2b27336bed2eb90',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1526-1550 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('5ee7d612edc8611a257ba783942ec2ad545b46eda7f5aee044504852cf45439d',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1551-1575 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('f0ffa9532ab265ab8afb2ad44638f90473db0cf8bfd39b2f7e698cd929c12ac3',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1576-1600 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('6684d68dbf1f62cf5a973c2b8e6c18b2a69b19d662500ad3160fa9899ec36f7f',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1601-1625 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('21e3d4bb5d70ce219a6e23b486c2ddc4a9f68387174e1d03af62884915508f4e',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1626-1650 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('341a3d1411e2c48d48db9f91650128e66a464522847988a1f5b01115971ab635',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1651-1675 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('824f6c460c0808594ad9277ea18f536989eb9f3c6d4aef1701683425a0108764',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1676-1700 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('01443b0e86dcc8623d550ba20fe29318445d500a8ee39ca83ae755c29574da1b',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1701-1725 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('c9e78bbd36d385728c32660b8cebe614a13cc2cf08a0e38c4793d5309eee0ebb',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1726-1750 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('7f9cc5366ab5f83e7f1f1241562deb403edf333e06dedffbc433a31dcad46684',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1751-1775 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('c1277cb084ab7fc32c399bcaee0926faa0c9b1876df969d6d7bc2fdeb01f4ee0',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1776-1800 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('4c98b5849e7015d5a8c1278ea379da8989b803b3012cfc2ec9e4cebf2b680b03',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1801-1825 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('2adba73c61c10ceeac2363928d80cbf70109dc5c0c90751f471722ab33f522eb',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1826-1850 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('66a853f5b1407f7fa395b8c5f988a8e3785a255d6594946ddbce907a104a53b0',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1851-1875 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('94bb266b5b366f6116e11e8d425839edeae8c1d7235818f8c992c1e8a82e5dd3',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1876-1900 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('d3ef91fd66821113ddc1fdeabffa5f96656867506e32f8cab1ffb16508ab075d',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1901-1925 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('c6073a330c07a930eb8131198ebd3e337f7934f61d6760b37a2b0179aa26da2b',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1926-1950 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('8a53e9ff2321767d5254eae9a96f6bf27c34a966c8e743690032d7c188f0b68e',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1951-1975 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('b66fa09e614a9138e3d3a3f7cd121b2ae6496f1620fc515e5adda7abb091fa69',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 1976-2000 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('5d20282a4ae33114451e240eed4996f11d9369f08c83babfce741968dbb5afa5',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2001-2025 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('91307124a1b0d9f1c090884b042bf2a5a18fb1a9a189c54e0fe1e65271add74e',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2026-2050 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('c64c587da26fbe97b7f214cfcc3b5868b052fe2884a978baa241943ca80ae768',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2051-2075 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('e54073cc30885609a4a26e5013cc0658f66daa6ca5f45edf562a9a8a2bce761c',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2076-2100 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('83503fda499296404a1c916fb61d4a41f7460301a5665e4764370bca1fba27c8',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2101-2125 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('4c5e762555220f53f6c800bb2fe91952202554e63ec04e5bd6206753e9caa3a1',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2126-2150 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('14498b74657bd8daf9200bdae374424194969990069774e6dbaf017a461f108d',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2151-2175 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('46df5f188ac09183132f4685f636084df1831c4fd7b4d9918ae4fe7ce70c7351',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2176-2200 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('ec6ab0926eed7b84491bfaa37de9bb0a2003daf27e2d82395f46afcc4db651d9',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2201-2225 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('26ff3882721c48faa17161e4e71a096d71a3f50f556cdbd651f48a222f083cb7',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2226-2250 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('7005864dd4ee8ea1c819fcb678c2225ed515324b24a2a32844342377123b7891',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2251-2275 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('9186855f5c87dd9657d094249e226052c5919a4a92a65c882e0ead4571e99da6',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2276-2300 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('f6d90981d0fa837dbfadee066e20ca353f4f403a70dd3e20e23ea9f878690485',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2301-2325 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('8f0b80063cb8db342e3b26c900bf945388ab9535a03adb47a549d30ce18e1ff4',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2326-2350 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('f7ebbb47d4b6f264b1a20bec50123239b7268c96f7d38422d5a303fc12f59801',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2351-2375 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2800,286000000),
  ('ae7103cedaacf898b8a3511b9cb853ff235b3362b4bd17d4253bab27fdf6edce',
   'auto-refill: fresh C1 base window, P7-P10 ordinals 2376-2399 on current revisions; Kimi K3.1 Pro, Qwen 3.8, DeepSeek V4 Pro, Mistral Large 4 on P7/P10; cells with at least 90% acceptance',
   2688,274560000)
ON CONFLICT (scope_sha256) DO NOTHING;

DO $reserve_check$
BEGIN
  IF (SELECT count(*) FROM arena_ops.approved_scopes
       WHERE enabled AND purpose LIKE 'auto-refill:%'
         AND (scope_sha256,slot_count,max_spend_microusd) IN (
         ('548e3abb314e26c5b399672649cc5f24689abc0629092fba72f8a6b35f473e34',2912,297440000::bigint),
         ('ab7244ec05526f6ad5a03056aed0950f7f61f888f71d29cbd0f3afaea4a1b90c',2800,286000000::bigint),
         ('1cd393351302b7df1d39cd31abd1fd3f42de93adb563dec804ce9a16fd972a12',2800,286000000::bigint),
         ('14d8b8c56f04c5ef2f59c743f26ad703a82ede6004c148433ddda4feef303525',2800,286000000::bigint),
         ('16c1e6e0970409866be5638c9dca0ce651510d755e66f6a9e9724b64e66bba5a',2800,286000000::bigint),
         ('600d687f89a3cd1d21c0a34b2a73839bb8349cad323e2e5204cc328d1a3f4127',2800,286000000::bigint),
         ('0149bd37f9a5d2559b2ae239da3e37089921c6a28d01291eb5ff6207ddf8e262',2800,286000000::bigint),
         ('3e6bb197ec799b97ee00f4d73c8bf76e1f92663408e662e298349b0669b12f8e',2800,286000000::bigint),
         ('9beafd8deebf4db74c037c05eedc602b34855ecf100316c2a41e6a03f61ef635',2800,286000000::bigint),
         ('bbed9ef97ab17f934b73ef02bea930afe0cb23d9733ee3c2fbabe7e9eb12e918',2800,286000000::bigint),
         ('76d0c757e9133726915438881ba6c2d87239038700f79553d8b9ec645d5d5d20',2800,286000000::bigint),
         ('a473b3326058399df8ba6f33c21aff0da4cd3c82d362e19e90afc3ff29f4c66c',2800,286000000::bigint),
         ('6194892cd44f8ca89d0f298fb15bfc36bf548ac9f9485021c826188a463653f7',2800,286000000::bigint),
         ('92fff8ee472ca60c06e9a6f8b4c2c345db55af9a00f3e981a2b27336bed2eb90',2800,286000000::bigint),
         ('5ee7d612edc8611a257ba783942ec2ad545b46eda7f5aee044504852cf45439d',2800,286000000::bigint),
         ('f0ffa9532ab265ab8afb2ad44638f90473db0cf8bfd39b2f7e698cd929c12ac3',2800,286000000::bigint),
         ('6684d68dbf1f62cf5a973c2b8e6c18b2a69b19d662500ad3160fa9899ec36f7f',2800,286000000::bigint),
         ('21e3d4bb5d70ce219a6e23b486c2ddc4a9f68387174e1d03af62884915508f4e',2800,286000000::bigint),
         ('341a3d1411e2c48d48db9f91650128e66a464522847988a1f5b01115971ab635',2800,286000000::bigint),
         ('824f6c460c0808594ad9277ea18f536989eb9f3c6d4aef1701683425a0108764',2800,286000000::bigint),
         ('01443b0e86dcc8623d550ba20fe29318445d500a8ee39ca83ae755c29574da1b',2800,286000000::bigint),
         ('c9e78bbd36d385728c32660b8cebe614a13cc2cf08a0e38c4793d5309eee0ebb',2800,286000000::bigint),
         ('7f9cc5366ab5f83e7f1f1241562deb403edf333e06dedffbc433a31dcad46684',2800,286000000::bigint),
         ('c1277cb084ab7fc32c399bcaee0926faa0c9b1876df969d6d7bc2fdeb01f4ee0',2800,286000000::bigint),
         ('4c98b5849e7015d5a8c1278ea379da8989b803b3012cfc2ec9e4cebf2b680b03',2800,286000000::bigint),
         ('2adba73c61c10ceeac2363928d80cbf70109dc5c0c90751f471722ab33f522eb',2800,286000000::bigint),
         ('66a853f5b1407f7fa395b8c5f988a8e3785a255d6594946ddbce907a104a53b0',2800,286000000::bigint),
         ('94bb266b5b366f6116e11e8d425839edeae8c1d7235818f8c992c1e8a82e5dd3',2800,286000000::bigint),
         ('d3ef91fd66821113ddc1fdeabffa5f96656867506e32f8cab1ffb16508ab075d',2800,286000000::bigint),
         ('c6073a330c07a930eb8131198ebd3e337f7934f61d6760b37a2b0179aa26da2b',2800,286000000::bigint),
         ('8a53e9ff2321767d5254eae9a96f6bf27c34a966c8e743690032d7c188f0b68e',2800,286000000::bigint),
         ('b66fa09e614a9138e3d3a3f7cd121b2ae6496f1620fc515e5adda7abb091fa69',2800,286000000::bigint),
         ('5d20282a4ae33114451e240eed4996f11d9369f08c83babfce741968dbb5afa5',2800,286000000::bigint),
         ('91307124a1b0d9f1c090884b042bf2a5a18fb1a9a189c54e0fe1e65271add74e',2800,286000000::bigint),
         ('c64c587da26fbe97b7f214cfcc3b5868b052fe2884a978baa241943ca80ae768',2800,286000000::bigint),
         ('e54073cc30885609a4a26e5013cc0658f66daa6ca5f45edf562a9a8a2bce761c',2800,286000000::bigint),
         ('83503fda499296404a1c916fb61d4a41f7460301a5665e4764370bca1fba27c8',2800,286000000::bigint),
         ('4c5e762555220f53f6c800bb2fe91952202554e63ec04e5bd6206753e9caa3a1',2800,286000000::bigint),
         ('14498b74657bd8daf9200bdae374424194969990069774e6dbaf017a461f108d',2800,286000000::bigint),
         ('46df5f188ac09183132f4685f636084df1831c4fd7b4d9918ae4fe7ce70c7351',2800,286000000::bigint),
         ('ec6ab0926eed7b84491bfaa37de9bb0a2003daf27e2d82395f46afcc4db651d9',2800,286000000::bigint),
         ('26ff3882721c48faa17161e4e71a096d71a3f50f556cdbd651f48a222f083cb7',2800,286000000::bigint),
         ('7005864dd4ee8ea1c819fcb678c2225ed515324b24a2a32844342377123b7891',2800,286000000::bigint),
         ('9186855f5c87dd9657d094249e226052c5919a4a92a65c882e0ead4571e99da6',2800,286000000::bigint),
         ('f6d90981d0fa837dbfadee066e20ca353f4f403a70dd3e20e23ea9f878690485',2800,286000000::bigint),
         ('8f0b80063cb8db342e3b26c900bf945388ab9535a03adb47a549d30ce18e1ff4',2800,286000000::bigint),
         ('f7ebbb47d4b6f264b1a20bec50123239b7268c96f7d38422d5a303fc12f59801',2800,286000000::bigint),
         ('ae7103cedaacf898b8a3511b9cb853ff235b3362b4bd17d4253bab27fdf6edce',2688,274560000::bigint)))
     <> 48 THEN
    RAISE EXCEPTION 'approved auto-refill reserves differ';
  END IF;
END
$reserve_check$;
COMMIT;
