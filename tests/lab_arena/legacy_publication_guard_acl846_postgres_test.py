"""The existing round trigger and named grants survive removing PUBLIC EXECUTE."""
from contextlib import closing
from pathlib import Path

import pytest

from tests.lab_arena.lab_arena_pg_harness import database_with_lab_arena_migration


SQL = (Path(__file__).resolve().parents[2] / "scripts" /
       "846-restrict-historical-publication-trigger.sql").read_text(encoding="utf-8")
GUARD = "public.lab_arena_sep15_rerun_publication_guard_v1()"


def test_only_the_default_grant_is_removed():
    for driver, dsn in database_with_lab_arena_migration(()):
        with closing(driver.connect(**dsn)) as conn, conn.cursor() as cur:
            conn.autocommit = True
            cur.execute(SQL)  # Fresh deployments lack the historical function.
            cur.execute("""
                CREATE ROLE lab_arena_owner;
                CREATE ROLE queue_acl_test_user;
                CREATE TABLE public.lab_arena_rounds(id int PRIMARY KEY);
                ALTER TABLE public.lab_arena_rounds OWNER TO lab_arena_owner;
                GRANT CREATE ON SCHEMA public TO lab_arena_owner;
                GRANT UPDATE, SELECT ON public.lab_arena_rounds TO queue_acl_test_user;
                SET ROLE lab_arena_owner;
                INSERT INTO public.lab_arena_rounds VALUES (1);
                CREATE FUNCTION public.lab_arena_sep15_rerun_publication_guard_v1()
                  RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER SET search_path=pg_catalog
                  AS $$BEGIN RAISE EXCEPTION 'test publication guard fired'; END$$;
                CREATE TRIGGER lab_arena_sep15_rerun_publication_guard BEFORE UPDATE
                  ON public.lab_arena_rounds FOR EACH ROW
                  EXECUTE FUNCTION public.lab_arena_sep15_rerun_publication_guard_v1();
                GRANT EXECUTE ON FUNCTION public.lab_arena_sep15_rerun_publication_guard_v1()
                  TO PUBLIC, anon, authenticated;
            """)
            # Missing explicit grants must abort without removing PUBLIC.
            with pytest.raises(driver.errors.RaiseException, match="Missing explicit"):
                cur.execute(SQL)
            cur.execute("ROLLBACK")
            cur.execute("SELECT has_function_privilege('queue_acl_test_user',%s,'EXECUTE')", (GUARD,))
            assert cur.fetchone() == (True,)
            cur.execute(f"GRANT EXECUTE ON FUNCTION {GUARD} TO service_role")
            cur.execute(f"GRANT EXECUTE ON FUNCTION {GUARD} TO authenticated WITH GRANT OPTION")

            def catalog():
                cur.execute("""
                    SELECT pg_get_functiondef(p.oid),t.oid,t.tgenabled,pg_get_triggerdef(t.oid),
                           (SELECT jsonb_agg(to_jsonb(a) ORDER BY a.grantee,a.grantor)
                            FROM aclexplode(p.proacl) a WHERE a.grantee<>0)
                    FROM pg_proc p JOIN pg_trigger t ON t.tgfoid=p.oid WHERE p.oid=%s::regprocedure
                """, (GUARD,))
                return cur.fetchone()

            before = catalog()
            assert before and before[2] == "O"
            for _ in range(2):
                cur.execute(SQL)
                assert catalog() == before
            cur.execute("RESET ROLE")
            cur.execute("SET ROLE queue_acl_test_user")
            cur.execute("SELECT has_function_privilege(current_user,%s,'EXECUTE')", (GUARD,))
            assert cur.fetchone() == (False,)
            with pytest.raises(driver.errors.RaiseException, match="test publication guard fired"):
                cur.execute("UPDATE public.lab_arena_rounds SET id=id WHERE id=1")
