"""Tests for the solution -> student notebook conversion."""

import re
import sys
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_student_notebook import make_student_notebook, strip_source  # noqa: E402


def test_strip_keeps_indentation():
    src = "def f(x):\n    # SOLUTION BEGIN\n    return x\n    # SOLUTION END\n"
    assert strip_source(src, "t") == "def f(x):\n    # YOUR CODE HERE\n    raise NotImplementedError"


def test_strip_with_task_and_skeleton():
    src = "def f(x):\n    # SOLUTION BEGIN: square x\n    y = x * x\n    # STUDENT: y = ...\n    return y\n    # SOLUTION END\n"
    assert strip_source(src, "t") == (
        "def f(x):\n"
        "    # TODO: square x\n"
        '    raise NotImplementedError("Student exercise: square x")\n'
        "    y = ..."
    )


def test_strip_rejects_unbalanced_markers():
    with pytest.raises(ValueError):
        strip_source("# SOLUTION BEGIN\nx = 1\n", "t")
    with pytest.raises(ValueError):
        strip_source("x = 1\n# SOLUTION END\n", "t")


def test_solution_notebooks_have_no_leaks(tmp_path):
    """Every solution notebook must convert, and the result must contain no solution."""
    for src in sorted((ROOT / "solutions").glob("*.ipynb")):
        dst = tmp_path / src.name
        make_student_notebook(src, dst)
        nb = nbformat.read(dst, as_version=4)
        for cell in nb.cells:
            assert not re.search(r"#\s*(SOLUTION|STUDENT:)", cell.source), f"{src.name}: marker leaked"
            assert "SOLUTION CELL" not in cell.source, f"{src.name}: solution cell leaked"
            if cell.cell_type == "code":
                assert cell.outputs == []
