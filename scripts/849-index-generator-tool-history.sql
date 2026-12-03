-- The signed-cap check looks for any earlier job billed to both providers.
CREATE INDEX CONCURRENTLY IF NOT EXISTS collection_generator_with_tool_history
ON public.collection_jobs (openrouter_key_id) WHERE deepline_key_id IS NOT NULL;
