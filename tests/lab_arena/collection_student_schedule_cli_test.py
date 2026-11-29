"""The public compiler CLI must select the same student as its program builder."""

from types import SimpleNamespace

import pytest

from lab_arena import collection_programs as programs
from scripts import collection_program_schedule as schedule


def test_cli_carries_explicit_approved_student_to_compiler(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(schedule, "compile_program", lambda args: seen.append(args) or [])
    paths = [arg for flag in ("prompt", "directory", "inputs", "champion-repo", "poet-repo")
             for arg in ("--" + flag, str(tmp_path))]
    assert schedule.cli(["C3", "--family", "P9", "--student-model",
                         "ThinkingMachines/Inkling-2-Mini", "--cap-microusd", "100000", *paths]) == 0
    assert seen[0].student_model == programs.INKLING_STUDENT


def test_student_selection_cannot_silently_change_teacher_collection():
    args = SimpleNamespace(collection="C1", student_model=programs.INKLING_STUDENT,
                           environment_file=None)
    with pytest.raises(ValueError, match="student model.*C3"):
        schedule.compile_program(args)


def test_compiler_requires_an_explicit_funded_cap(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(schedule, "compile_program", lambda args: seen.append(args) or [])
    paths = [arg for flag in ("prompt", "directory", "inputs", "champion-repo", "poet-repo")
             for arg in ("--" + flag, str(tmp_path))]
    with pytest.raises(SystemExit) as exc:
        schedule.cli(["C1", "--family", "P9", *paths])
    assert exc.value.code == 2
    assert not seen
