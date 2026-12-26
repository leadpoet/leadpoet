-- Cancel both halves of 832 before their first selection. Preserve the
-- original registrations, input commitments and all accounting records.
-- The batch IDs, openings and sorted scope digest come from 1188 and 1191.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
SELECT pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $cancel$
DECLARE
  batches constant text[] := ARRAY[
    'pool-3b67bf7835770974bb76b0b7979d2d61b22589c76f2e47e3e56fe7b3910b0406',
    'pool-41a2578dc5f72f2f025b7de8812816de663b8718ea3fe2539e5acbdc7068cdad',
    'pool-42b30e5c27a51d556c0baf4f9054c3b3882f76ee2a1a78e28aecfcc01d9aff5a',
    'pool-5c6fdf73579cf58f6ce61ad7d9d8a6bad10b8abc0d3bf1a2ca3bfd5886dc772b',
    'pool-60dd03728e98d72268cd96d39a5ff9c1254489eb3ad4a3e967c9ec093c53e3a4',
    'pool-678d15110adebf1aa81370e45eb8c0b015fe132cef98c1d556b48e17dbc2b510',
    'pool-75197f05d0aca2323758512c20417e7e59b647d53222880eb44870aa93a549e3',
    'pool-9e20223c8a304699398cf69241b478902af5f64e776f1f5370ce2fc7faedbe7f',
    'pool-b1b5b1e24815f7da33a386c811c6f21e99c8907f5e5933e9845aa479bfb6d3cb',
    'pool-d656826a9d7f44e71a0dc33dc70b6ce82783fb0e035c351908e9438d53e3995f',
    'pool-d96680f40cf14d630c8825899d3aed9f684925dfa9bd7040aa5c462149a70799',
    'pool-d9b69df6f03e9720b06195508fbc645c392213519d2ee2453b46400fca2be941'];
  openings constant text[] := ARRAY[
    '1f8fc5b81785a9adf2dee7f44e999d0780b7e703501a29099673179acc127edf',
    '3ea2c307465c568f2c0099ad0d1bbb392044b3912b3251aefbd8dafb2fbb92db',
    '581633171042be9c4fe49d991cced1407d07af833da509d985586e3c3136cef5',
    '8158e56aeef880d7f2a2ccc81fad5181f2d5eaf662d722ddbe23f42e912e53e1',
    '8e437939282b04d9811a481e7de513b895c688a85a424a2bfd4626b1c276aff4',
    'c3ef3df143e1d4ed0716ccb1d84cd65eb25c2695fcc54fa6af0ee5e4d96e9177'];
  scopes text[];
  live_count integer;
BEGIN
  SELECT array_agg(scope_sha256 ORDER BY scope_sha256 COLLATE "C"),
         count(*) FILTER (WHERE enabled)
    INTO scopes,live_count
    FROM (SELECT scope_sha256,enabled FROM arena_ops.approved_scopes
           WHERE starts_with(purpose,'Fresh code 832 (sales-fresh-2026-12-25) wave ')
              OR starts_with(purpose,'Fresh writing 832 (sales-fresh-2026-12-25) wave ')
           ORDER BY scope_sha256 FOR UPDATE) locked;
  IF cardinality(scopes) IS DISTINCT FROM 238
     OR encode(sha256(convert_to(array_to_string(scopes,''),'UTF8')),'hex')
        IS DISTINCT FROM 'e1147bed0ee20443a8cd94cec06c6e3a0c9659340269ac1b4eb866f368f0ba0a'
     OR NOT openings <@ scopes
     OR live_count NOT IN (0,6)
     OR EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes)
                  AND enabled AND (scope_sha256<>ALL(openings) OR slot_count<>2))
     OR (SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=ANY(batches))<>12
  THEN RAISE EXCEPTION '832 registration or opening differs'; END IF;
  IF EXISTS (SELECT FROM arena_ops.priority_audit WHERE scope_sha256=ANY(scopes))
     OR EXISTS (SELECT FROM public.collection_selected_slots WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_jobs WHERE batch_id=ANY(batches))
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch=ANY(batches) OR successor_batch=ANY(batches))
  THEN RAISE EXCEPTION '832 already has activity'; END IF;
  UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256=ANY(openings) AND enabled;
  IF EXISTS (SELECT FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(scopes) AND enabled)
  THEN RAISE EXCEPTION '832 incomplete cancellation'; END IF;
END $cancel$;
COMMIT;
