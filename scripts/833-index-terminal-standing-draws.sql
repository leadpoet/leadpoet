-- Bound the recent outcome read per original funding key without blocking writers.
CREATE INDEX CONCURRENTLY IF NOT EXISTS collection_recent_terminal_draws_by_key_model
 ON public.collection_jobs(openrouter_key_id,model,finished_at DESC,job_id DESC)
 WHERE mode='live' AND status IN ('accepted','rejected','failed');
