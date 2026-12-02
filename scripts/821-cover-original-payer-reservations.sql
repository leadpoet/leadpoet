-- The signed-room proof sums original reservations for one key fingerprint.
-- Keep funded writes available while PostgreSQL builds this covering index.
CREATE INDEX CONCURRENTLY IF NOT EXISTS collection_calls_payer_reservation_idx
ON public.collection_calls (key_id, reserved_microusd)
WHERE key_id IS NOT NULL;
