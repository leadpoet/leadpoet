-- An unregistered higher-priority pack cannot establish spendable surplus.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='30s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $confirmed$
DECLARE
    target regprocedure := 'public.collection_phase_grant_map_v1(text)'::regprocedure;
    original text;
    before text := 'WHEN frozen_pack.batch_id IS NOT NULL AND (frozen_pack.budgets->>(frozen_pack.models->>h.slot))::bigint IS DISTINCT FROM h.draw_cap THEN 1';
    after text := 'WHEN (frozen_pack.budgets->>(frozen_pack.models->>h.slot))::bigint IS DISTINCT FROM h.draw_cap THEN 1';
    attributes jsonb;
BEGIN
    SELECT pg_get_functiondef(p.oid), to_jsonb(p)-'prosrc'
    INTO STRICT original, attributes FROM pg_proc p
    WHERE p.oid=target AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef;
    IF cardinality(string_to_array(original, before)) <> 2 THEN
        RAISE EXCEPTION 'unexpected priority spending-floor definition';
    END IF;
    EXECUTE replace(original, before, after);
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=target) IS DISTINCT FROM attributes THEN
        RAISE EXCEPTION 'priority spending-floor permissions changed';
    END IF;
END $confirmed$;
COMMIT;
