-- Research selection obtains its own signed payer capacity and epoch liability.
-- The sales-only preflight did the same ledger work and discarded its result.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='45s';
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $patch$
DECLARE
    fn regprocedure := 'public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure;
    original text;
    attrs jsonb;
    prior_acl aclitem[];
    had_create boolean;
    start_sales text := 'bill_rooms:=CASE WHEN NOT research_pool THEN public.collection_unpriced_route_funds_v1(p_routes) END;';
    guarded_sales text := E'IF NOT research_pool THEN\n       bill_rooms:=public.collection_unpriced_route_funds_v1(p_routes);';
    after_sales text := 'first_rank_only:=NOT research_pool AND EXISTS (';
    research_limit text := 'available:=least(available,trunc(greatest(0,gov_limit-public.collection_epoch_liability_v1(p_epoch))::numeric*10000/15000)::bigint);';
BEGIN
    SELECT pg_get_functiondef(fn),to_jsonb(p)-'prosrc' INTO STRICT original,attrs
    FROM pg_proc p WHERE p.oid=fn AND p.proowner='lab_arena_owner'::regrole AND p.prosecdef AND p.provolatile='v';
    IF strpos(original,guarded_sales)>0 THEN RETURN; END IF;
    -- Both the separate-payer and legacy research paths must enforce their own
    -- epoch bound after choosing research funds. Keep their original reads.
    IF cardinality(string_to_array(original,start_sales))<>2
       OR cardinality(string_to_array(original,after_sales))<>2
       OR strpos(original,after_sales)<=strpos(original,start_sales)
       OR cardinality(string_to_array(split_part(original,after_sales,2),research_limit))<>3 THEN
        RAISE EXCEPTION 'unexpected governed sales or research funding preflight';
    END IF;
    SELECT nspacl,has_schema_privilege('lab_arena_owner','public','CREATE') INTO prior_acl,had_create
    FROM pg_namespace WHERE nspname='public';
    GRANT CREATE ON SCHEMA public TO lab_arena_owner;
    EXECUTE replace(replace(original,start_sales,guarded_sales),after_sales,E'END IF;\n     '||after_sales);
    IF NOT had_create THEN REVOKE CREATE ON SCHEMA public FROM lab_arena_owner; END IF;
    IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE p.oid=fn) IS DISTINCT FROM attrs
       OR (SELECT nspacl FROM pg_namespace WHERE nspname='public') IS DISTINCT FROM prior_acl THEN
        RAISE EXCEPTION 'governed claim authority changed';
    END IF;
END $patch$;
COMMIT;
