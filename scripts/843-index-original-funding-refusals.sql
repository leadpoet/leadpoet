-- Native funding checks join these sparse refusals back to their original
-- payer and submission time. Keep concurrent requests and late bills writable.
CREATE INDEX CONCURRENTLY IF NOT EXISTS collection_original_funding_refusals
ON public.collection_call_receipts(job_id,request_id)
WHERE http_status IN (401,402);
