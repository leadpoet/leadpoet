-- A missing GET /generation is not a statement of account. Keep unpriced
-- calls on the original sweep until an exact bill arrives. No ledger edits.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='5s';
SET LOCAL statement_timeout='60s';
DO $proof$
DECLARE
 f regprocedure := 'public.collection_billing_subject_v1(uuid,text)'::regprocedure;
 old_rpc regprocedure := 'public.collection_settle_unbilled_refusal_v1(uuid,text,text,text,text)'::regprocedure;
 src text; attrs jsonb; old_attrs jsonb;
 needle constant text := $q$'generation',r.provider_id,'response_hash',r.response_hash$q$;
 replacement constant text := $q$'original_http_status',r.http_status,'generation',r.provider_id,'response_hash',r.response_hash$q$;
BEGIN
 SELECT pg_get_functiondef(oid),to_jsonb(p)-'prosrc' INTO STRICT src,attrs
 FROM pg_proc p WHERE oid=f AND proowner='lab_arena_owner'::regrole AND prosecdef;
 SELECT to_jsonb(p)-'prosrc' INTO STRICT old_attrs FROM pg_proc p
 WHERE oid=old_rpc AND proowner='lab_arena_owner'::regrole AND prosecdef
 AND encode(sha256(convert_to(prosrc,'UTF8')),'hex') IN (
   '54e50004eb31ddb65ba4363a01c9b9b392187059963a1450dface7e671d47e87', -- 877
   'f93ac37e02578572ed64f6db47b0a030d3243ffde66807e45153c0e319b76dc3'  -- already installed
 );
 IF cardinality(string_to_array(src,needle))<>2 THEN RAISE EXCEPTION 'unexpected billing subject'; END IF;
 IF strpos(src,replacement)=0 THEN
   IF strpos(src,'original_http_status')<>0 THEN RAISE EXCEPTION 'unexpected billing status'; END IF;
   EXECUTE replace(src,needle,replacement);
 END IF;
 -- Old clients can still ask, but a caller-supplied digest and age can never
 -- authorize a settlement. Exact bills use the existing append-only RPC.
 CREATE OR REPLACE FUNCTION public.collection_settle_unbilled_refusal_v1(
  p_job uuid,p_request text,p_generation text,p_response_hash text,p_lookup_hash text)
 RETURNS jsonb LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog AS $body$
 BEGIN
  RETURN jsonb_build_object('status','unresolved','reason','original_bill_required');
 END $body$;
 IF (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=f) IS DISTINCT FROM attrs OR
    (SELECT to_jsonb(p)-'prosrc' FROM pg_proc p WHERE oid=old_rpc) IS DISTINCT FROM old_attrs
 THEN RAISE EXCEPTION 'billing function attributes changed'; END IF;
END $proof$;
NOTIFY pgrst,'reload schema';
COMMIT;
