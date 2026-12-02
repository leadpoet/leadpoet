-- Sum the original bigint reservations into a numeric subtotal for each key.
-- The multiplier is constant within a key, including all its historical rows.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';

DO $migration$
DECLARE
 fn regprocedure:='public.collection_clipped_signed_room_v1(uuid,bigint,uuid)'::regprocedure;
 original text; definition text; attributes jsonb;
 before_sum text:=$before$(SELECT coalesce(sum(greatest(c.reserved_microusd,0)::numeric *
                CASE WHEN h.key_id=p_key THEN 1 ELSE 2 END),0)
          FROM public.collection_keys k JOIN public.collection_keys h
            ON h.provider=k.provider AND h.fingerprint=k.fingerprint
          JOIN public.collection_calls c ON c.key_id=h.key_id WHERE k.key_id=p_key)$before$;
 after_sum text:=$after$(SELECT coalesce(sum(reservations.amount *
                CASE WHEN h.key_id=p_key THEN 1 ELSE 2 END),0)
          FROM public.collection_keys k JOIN public.collection_keys h
            ON h.provider=k.provider AND h.fingerprint=k.fingerprint
          CROSS JOIN LATERAL (
            SELECT sum(greatest(c.reserved_microusd,0)) AS amount
            FROM public.collection_calls c WHERE c.key_id=h.key_id
          ) reservations
          WHERE k.key_id=p_key)$after$;
BEGIN
 SELECT f.prosrc,pg_get_functiondef(f.oid),to_jsonb(f)-'prosrc'
 INTO STRICT original,definition,attributes FROM pg_proc f
 WHERE f.oid=fn AND f.proowner='lab_arena_owner'::regrole AND NOT f.prosecdef AND f.provolatile='s';
 IF encode(sha256(convert_to(original,'UTF8')),'hex')='c56976bddc21eed28aa3100df746452e7fd774aa55d8a496713b23c1724b4a79' THEN RETURN; END IF;
 IF encode(sha256(convert_to(original,'UTF8')),'hex')<>'4857860bce7b5279286f9d512f444701d476c4b069bad8cbadacc0feea1477bb'
    OR cardinality(string_to_array(original,before_sum))<>2 THEN
   RAISE EXCEPTION 'unexpected signed-room reservation proof';
 END IF;
 EXECUTE replace(definition,before_sum,after_sum);
 IF NOT EXISTS (SELECT FROM pg_proc f WHERE f.oid=fn AND to_jsonb(f)-'prosrc'=attributes
        AND encode(sha256(convert_to(f.prosrc,'UTF8')),'hex')='c56976bddc21eed28aa3100df746452e7fd774aa55d8a496713b23c1724b4a79') THEN
   RAISE EXCEPTION 'signed-room proof source or authority changed';
 END IF;
END $migration$;
COMMIT;
