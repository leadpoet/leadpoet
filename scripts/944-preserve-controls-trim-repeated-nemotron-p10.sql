-- Retire 2,488 unissued off-mode repeats from three exact 943 windows.
-- At the decision cutoff these P10 cells had at least two completed off-mode
-- failures and no off-mode pass. All 462 P10 controls and the untouched second
-- Nemotron window are retained. Native receipt hashes fix the decision even
-- if subsequent jobs or grade corrections change what a live screen would pick.
BEGIN;
SET LOCAL search_path = pg_catalog;
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '60s';

CREATE TEMP TABLE repeat_trim_windows (
  old_hash text PRIMARY KEY, new_hash text NOT NULL UNIQUE,
  old_count integer NOT NULL, new_count integer NOT NULL
) ON COMMIT DROP;
INSERT INTO repeat_trim_windows VALUES
  ('1e2e96123653f90c8e918049b1afad50b12fb6b7258bb07384787b094dae5437','0f071eed328a6e7e7119cac97e2837b5876c03e468c994feaa18efc8ad3eb922',2715,1474),
  ('67de5fd775300d4f87c8ff0905af900dca7241769c8cf51b204ccbb60563089d','9ebe347362e92425528b161f0147fa32dacce93f893b7b6b5bd87eedaebfb7b5',2715,2441),
  ('d5a34930419911a3c8102556d02801394ef9572620b0e3744d9e74252202b9f4','51e93077df3df7f1a2ca559ee866c4ba2e32cbc36d15c02adaf1193fffbdbcd8',2716,1743);

-- Only read the fixed study cohort, outside the allocator locks. The SHA256
-- modulus is the same deterministic control assignment as reasoning_control_draw.
CREATE TEMP TABLE repeat_trim_failed_cells ON COMMIT DROP AS
  SELECT j.batch_id,j.scenario_id
    FROM public.collection_jobs j
   WHERE j.network='finney' AND j.netuid=71 AND j.mode='live'
     AND j.model='nvidia/nemotron-3.5-super-vl' AND j.scenario_id LIKE 'P10-%'
     AND j.created_at >= timestamptz '2026-12-12 07:20:00+00'
     AND j.created_at <= timestamptz '2026-12-12 22:58:06.002472+00'
     AND j.finished_at <= timestamptz '2026-12-12 22:58:06.002472+00'
     AND j.status='accepted' AND j.artifact_sha256 IS NOT NULL
     AND j.quality->>'training_status' IN ('accepted','code_rejected')
     AND mod(('x'||substr(encode(sha256(convert_to(j.batch_id||':'||j.slot::text,'UTF8')),'hex'),1,8))::bit(32)::bigint,10)<>0
   GROUP BY j.batch_id,j.scenario_id
  HAVING count(*)>=2 AND bool_and(j.quality->>'training_status'='code_rejected');
CREATE UNIQUE INDEX ON repeat_trim_failed_cells(batch_id,scenario_id);
ANALYZE repeat_trim_failed_cells;

-- Use the refill and normal claim order. Lock the approvals before the claim
-- lock to serialize with the manual queue operator's SELECT FOR SHARE.
SELECT pg_advisory_xact_lock(hashtextextended('collection_refill:finney:71',0));
DO $lock_approvals$
BEGIN
  PERFORM 1 FROM arena_ops.approved_scopes s JOIN pg_temp.repeat_trim_windows w
    ON w.old_hash=s.scope_sha256 ORDER BY s.scope_sha256 FOR UPDATE OF s;
END
$lock_approvals$;
SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0));

DO $trim$
DECLARE
  w record;
  old_scope arena_ops.approved_scopes%ROWTYPE;
  original text;
  retained text;
  cut jsonb;
  parent_applied boolean;
  issued integer;
  replacement_purpose text;
BEGIN
  FOR w IN SELECT * FROM pg_temp.repeat_trim_windows ORDER BY old_hash LOOP
    SELECT * INTO STRICT old_scope FROM arena_ops.approved_scopes WHERE scope_sha256=w.old_hash;
    IF old_scope.purpose NOT LIKE 'auto-refill: C1 base late window, reasoning-off lane, Nemotron %'
       OR old_scope.slot_count<>w.old_count OR old_scope.max_spend_microusd<>w.old_count*25000 THEN
      RAISE EXCEPTION 'original 943 scope differs';
    END IF;
    SELECT EXISTS(SELECT FROM arena_ops.priority_audit a WHERE a.scope_sha256=w.old_hash AND a.applied)
      INTO parent_applied;
    replacement_purpose := 'auto-refill: C1 base late window, reasoning-off lane, '||
      split_part(old_scope.purpose,', ',3)||', '||w.new_count||' retained draws after P10 trim';
    IF NOT old_scope.enabled THEN
      IF NOT EXISTS(SELECT FROM arena_ops.approved_scopes s WHERE s.scope_sha256=w.new_hash
          AND s.purpose=replacement_purpose AND s.slot_count=w.new_count
          AND s.max_spend_microusd=w.new_count*25000) THEN
        RAISE EXCEPTION 'original scope disabled outside this trim';
      END IF;
      CONTINUE;
    END IF;

    SELECT receipt INTO original FROM arena_ops.collection_auto_refill_reserves WHERE scope_sha256=w.old_hash;
    IF original IS NULL AND parent_applied THEN
      RAISE EXCEPTION 'missing applied parent receipt';
    END IF;
    IF original IS NOT NULL THEN
      IF encode(sha256(convert_to(original,'UTF8')),'hex')<>w.old_hash THEN
        RAISE EXCEPTION 'original private receipt digest differs';
      END IF;
      WITH separated AS (
        SELECT r.draw,r.ord,
               f.batch_id IS NOT NULL AND r.draw->>3='nvidia/nemotron-3.5-super-vl'
               AND (r.draw->>5)::bigint=25000
               AND mod(('x'||substr(encode(sha256(convert_to((r.draw->>0)||':'||(r.draw->>1),'UTF8')),'hex'),1,8))::bit(32)::bigint,10)<>0 AS drop_draw
          FROM jsonb_array_elements(original::jsonb->'slots') WITH ORDINALITY AS r(draw,ord)
          LEFT JOIN pg_temp.repeat_trim_failed_cells f ON (f.batch_id,f.scenario_id)=(r.draw->>0,r.draw->>2)
      ) SELECT jsonb_set(original::jsonb,'{slots}',jsonb_agg(draw ORDER BY ord) FILTER(WHERE NOT drop_draw))::text,
               jsonb_agg(draw ORDER BY ord) FILTER(WHERE drop_draw)
          INTO retained,cut FROM separated;
      IF encode(sha256(convert_to(retained,'UTF8')),'hex') IS DISTINCT FROM w.new_hash
         OR jsonb_array_length(cut) IS DISTINCT FROM w.old_count-w.new_count THEN
        RAISE EXCEPTION 'frozen repeat decision differs from the authorized receipt';
      END IF;

      IF EXISTS (
        SELECT FROM public.collection_selected_slots s JOIN jsonb_array_elements(cut) c(draw)
          ON (s.batch_id,s.slot)=(c.draw->>0,(c.draw->>1)::integer)
         WHERE (NOT parent_applied OR s.work_rank IS DISTINCT FROM 0
                OR s.draw_cap IS DISTINCT FROM (c.draw->>5)::bigint)
           AND NOT EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot))
      ) THEN
        RAISE EXCEPTION 'an independent selection changed an unissued target';
      END IF;
      SELECT count(*) INTO issued FROM jsonb_array_elements(cut) c(draw)
       WHERE EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(c.draw->>0,(c.draw->>1)::integer));
      RAISE NOTICE 'repeat trim %: % frozen target(s), % already issued and protected',
        left(w.old_hash,12),jsonb_array_length(cut),issued;
      IF parent_applied THEN
        -- Retained draws are already in the live queue or have run. Do not
        -- re-enqueue any of them, and leave every issued draw and its ledger intact.
        DELETE FROM public.collection_selected_slots s USING jsonb_array_elements(cut) AS c(draw)
         WHERE (s.batch_id,s.slot)=(c.draw->>0,(c.draw->>1)::integer)
           AND s.work_rank=0 AND s.draw_cap=(c.draw->>5)::bigint
           AND NOT EXISTS(SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot));
      END IF;
    END IF;

    UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256=w.old_hash;
    INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled,created_at)
      VALUES(w.new_hash,replacement_purpose,w.new_count,w.new_count*25000,NOT parent_applied,old_scope.created_at);
    IF original IS NOT NULL AND NOT parent_applied THEN
      -- The owner-only entry point validates every retained slot and cap.
      PERFORM arena_ops.register_auto_refill_reserve_v1(retained);
    END IF;
  END LOOP;
END
$trim$;
COMMIT;
