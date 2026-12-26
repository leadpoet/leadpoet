"""Hold every PC remainder unless all preceding approved evidence is intact."""

from tests.lab_arena.pc_main_opening_pg_test import SCRIPTS, db, first, stage


def test_remaining_after_openings(db):
    first(db)
    stage(
        db,
        (SCRIPTS / "1253-pc-main-remaining.sql").read_text(),
        312,
        [(i, "canary") for i in range(6, 102)],
        [(i, "held") for i in range(6, 102)],
        "68492111dd56a3cc90663f5f1054749229dfc9c9958126f0b7dfc95e8477933a",
        347128,
        451403,
        "PC101 canary",
        "PC006 held",
    )
