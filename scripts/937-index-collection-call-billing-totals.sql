-- The miner statement reader re-totals every provider call and receipt for each
-- of a miner's hundred most recent jobs on every request. Both tables are
-- append-only, so the rows are read far more often than they are written, and
-- the heap fetches dominate: the sibling miners roster measured ~2.5M receipt
-- reads for one page. Give each aggregate an index that carries the one column
-- it sums, so the per-job totals are index-only scans.
--
-- Additive only. No function changes, no behaviour change, no new rows.
-- Concurrent builds keep call reservations and receipt writes available.
-- Run as autocommit statements, one at a time, like 933.
-- A failed build leaves an INVALID index that IF NOT EXISTS then skips:
-- DROP INDEX CONCURRENTLY public.<name>, then re-run that statement.

-- collection_statement_v1 sums reserved_microusd and counts the funded calls of
-- one job: the partial predicate matches its `key_id IS NOT NULL` filter, so the
-- judge calls are not in the index at all.
CREATE INDEX CONCURRENTLY IF NOT EXISTS collection_calls_job_billing
ON public.collection_calls (job_id, request_id) INCLUDE (reserved_microusd)
WHERE key_id IS NOT NULL;

-- Its LEFT JOIN reads only cost_microusd from each receipt, and the primary key
-- already orders by (job_id, request_id); carrying the cost removes the heap
-- fetch behind every one of those lookups.
CREATE INDEX CONCURRENTLY IF NOT EXISTS collection_call_receipts_job_cost
ON public.collection_call_receipts (job_id, request_id) INCLUDE (cost_microusd);
