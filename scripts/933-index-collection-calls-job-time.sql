-- The public miners roster reads each job's newest funded call. Walk a job's
-- calls newest first instead of reading and sorting all of them. Concurrent
-- build keeps call reservations writable. Run as one autocommit statement.
-- A failed build leaves an INVALID index that IF NOT EXISTS then skips and 934
-- refuses: DROP INDEX CONCURRENTLY public.collection_calls_job_time, then re-run.
CREATE INDEX CONCURRENTLY IF NOT EXISTS collection_calls_job_time
ON public.collection_calls (job_id, created_at DESC);
