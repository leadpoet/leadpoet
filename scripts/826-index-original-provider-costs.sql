-- The signed-grant proof reads actual and late-settled costs from every original
-- provider receipt. A narrow index lets it read those same rows with less I/O.
CREATE INDEX CONCURRENTLY IF NOT EXISTS collection_receipts_original_cost_idx
ON public.collection_call_receipts (cost_microusd);
