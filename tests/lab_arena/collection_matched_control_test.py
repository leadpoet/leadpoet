from scripts import freeze_sales_sandbox as f
from tests.lab_arena.sales_training_freeze_test import row


def test_unrelated_base_cases_cannot_fill_the_control(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "packs", lambda *_: iter(()))
    students = [
        row(f"{fam}-{variant}-{ordinal}", f.STUDENT, 0, True, student=True,
            family=fam, variant=variant, ordinal=ordinal)
        for fam, variant, ordinal in [
            ("P9", "base", 50), ("P9", "brief", 50), ("P9", "review", 50),
            ("P9", "base", 52), ("P9", "base", 54), ("P10", "base", 56),
        ]
    ]
    manifest = f.freeze(tmp_path, tmp_path / "freeze", snapshot="1" * 64,
                        node_rows=[(r, "signed") for r in students])
    assert manifest["arm_counts"]["A12"]["examples"] == 0
    assert manifest["arm_counts"]["A13"]["examples"] == 0


def test_control_rows_use_the_treatment_ordinal_and_agent(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(f, "packs", lambda *_: iter(()))
    records = [row(f"b{i}", f.STUDENT, i, True, ordinal=50, student=True) for i in range(3)]
    records.extend([row("brief", f.STUDENT, 0, True, ordinal=50, student=True, variant="brief"),
                    row("review", f.STUDENT, 0, True, ordinal=50, student=True, variant="review"),
                    row("second", f.STUDENT, 0, True, ordinal=50, student=True, family="P10"),
                    row("a-unrelated", f.STUDENT, 0, True, ordinal=71, student=True)])
    dest = tmp_path / "matched"
    m = f.freeze(tmp_path, dest, snapshot="3" * 64, node_rows=[(r, "signed") for r in records])
    for arm, size in (("A12", 3), ("A13", 2)):
        assert m["arm_counts"][arm]["examples"] == m["controls"][arm]["examples"] == size
        controls = (dest / "arms" / (arm + "-control.jsonl")).read_text().splitlines()
        assert {json.loads(v)["run"] for v in controls} == {f"b{i}" for i in range(size)}

    records[3]["messages"][0]["content"] = "A different agent protocol."
    changed = f.freeze(tmp_path, tmp_path / "changed", snapshot="4" * 64,
                       node_rows=[(r, "signed") for r in records])
    assert changed["arm_counts"]["A12"]["examples"] == 0
    assert changed["arm_counts"]["A13"]["examples"] == 2
