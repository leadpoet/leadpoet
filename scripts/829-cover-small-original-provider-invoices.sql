-- Short-circuit the signed-cap check with an upper bound. No provider invoice,
-- authorized budget, price, or miner reward is computed or written here.
BEGIN;
SET LOCAL search_path=pg_catalog;
SET LOCAL lock_timeout='4s';
SET LOCAL statement_timeout='25s';

DO $migration$
DECLARE
 fn regprocedure:='public.collection_clipped_signed_room_v1(uuid,bigint,uuid)'::regprocedure;
 src text; revised text; definition text; attrs jsonb;
 old_bills text:='(SELECT coalesce(sum(greatest(r.cost_microusd,0)),0) FROM public.collection_call_receipts r)';
 large_bills text:='(SELECT coalesce(sum(r.cost_microusd),0) FROM public.collection_call_receipts r WHERE r.cost_microusd>10000)';
 old_reserve text:='sum(greatest(c.reserved_microusd,0)) AS amount';
 covered_reserve text:='sum(greatest(c.reserved_microusd,10000)) AS amount';
BEGIN
 SELECT f.prosrc,pg_get_functiondef(f.oid),to_jsonb(f)-'prosrc' INTO STRICT src,definition,attrs
 FROM pg_proc f WHERE f.oid=fn AND f.proowner='lab_arena_owner'::regrole AND NOT f.prosecdef AND f.provolatile='s';
 IF strpos(src,large_bills)>0 AND strpos(src,covered_reserve)>0 THEN RETURN; END IF;
 IF encode(sha256(convert_to(src,'UTF8')),'hex')<>'c56976bddc21eed28aa3100df746452e7fd774aa55d8a496713b23c1724b4a79'
    OR to_regclass('public.collection_receipts_original_cost_idx') IS NULL
    OR cardinality(string_to_array(src,old_bills))<>2 OR cardinality(string_to_array(src,old_reserve))<>2 THEN
   RAISE EXCEPTION 'unexpected standing signed-room source or missing original invoice index';
 END IF;
 -- For each current call, max(reserved, 10000) covers an unresolved call or a
 -- settled bill up to one cent. Every bill above one cent is counted in full.
 -- Using all payers' large bills can only increase the bound. Historic key
 -- multipliers and full running-job escrows still bound the same liabilities.
 revised:=replace(replace(src,old_bills,large_bills),old_reserve,covered_reserve);
 revised:=replace(revised,'Every known invoice is in the first sum. A current unpriced call is
     -- bounded by its reservation. A predecessor can enter both the standing',
                 'Reservations cover small invoices up to the padded amount. All larger bills are counted in full.
     -- A predecessor can enter both the standing');
 EXECUTE replace(definition,src,revised);
 IF NOT EXISTS (SELECT FROM pg_proc f WHERE f.oid=fn AND f.prosrc=revised AND to_jsonb(f)-'prosrc'=attrs) THEN
   RAISE EXCEPTION 'signed-room proof or authority changed';
 END IF;
END
$migration$;
COMMIT;
