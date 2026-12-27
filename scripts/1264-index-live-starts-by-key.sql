-- 1265 asks which funding key paid the latest start. Read each key's newest live start with one probe
-- instead of sorting its history. Concurrent build keeps claims writable. Run as one autocommit statement.
-- A failed build leaves an INVALID index that IF NOT EXISTS then skips and 1265 refuses:
-- DROP INDEX CONCURRENTLY public.collection_live_starts_by_key, then re-run.
CREATE INDEX CONCURRENTLY IF NOT EXISTS collection_live_starts_by_key
ON public.collection_jobs (openrouter_key_id, created_at DESC) WHERE mode='live';
