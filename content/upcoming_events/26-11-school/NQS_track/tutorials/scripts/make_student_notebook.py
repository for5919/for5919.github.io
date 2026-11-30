#!/usr/bin/env python
"""Generate the student notebook(s) from the solution notebook(s).

The solution notebook in ``solutions/`` is the single source of truth.
Inside code cells, everything between a ``# SOLUTION BEGIN`` and a
``# SOLUTION END`` line is replaced by a stub that raises NotImplementedError
(keeping the indentation of the BEGIN marker).  ``# SOLUTION BEGIN: <task>``
puts <task> into the error message.  Lines inside the block of the form
``# STUDENT: <code>`` appear as ``<code>`` after the stub, e.g. to give a skeleton.

A code cell that contains the line ``# SOLUTION CELL`` is dropped entirely, and
so is a markdown cell that contains ``<!-- SOLUTION CELL -->`` (e.g. answers to
discussion questions).  Outputs and execution counts are cleared.  In markdown
cells the path ``solutions/<solution notebook>`` becomes ``notebooks/<student
notebook>``, so the Colab badge of each version opens that version.

Usage (from the repository root)::

    python scripts/make_student_notebook.py                # all notebooks in solutions/
    python scripts/make_student_notebook.py solutions/x.ipynb [--out notebooks/x.ipynb]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SOLUTIONS_DIR = ROOT / "solutions"
STUDENT_DIR = ROOT / "notebooks"

BEGIN = re.compile(r"^(\s*)#\s*SOLUTION BEGIN\b:?\s*(.*)$")
END = re.compile(r"^\s*#\s*SOLUTION END\b.*$")
STUDENT = re.compile(r"^\s*#\s*STUDENT: ?(.*)$")
DROP_CELL = re.compile(r"^\s*#\s*SOLUTION CELL\b.*$")
DROP_MARKDOWN = "<!-- SOLUTION CELL -->"


def placeholder(task):
    if not task:
        return ["# YOUR CODE HERE", "raise NotImplementedError"]
    return [f"# TODO: {task}", f'raise NotImplementedError("Student exercise: {task}")']


def strip_source(src: str, where: str) -> str:
    out: list[str] = []
    inside = False
    indent = ""
    for lineno, line in enumerate(src.splitlines(), start=1):
        if BEGIN.match(line):
            if inside:
                raise ValueError(f"{where}: nested SOLUTION BEGIN at line {lineno}")
            inside = True
            indent, task = BEGIN.match(line).groups()
            out.extend(indent + p for p in placeholder(task.strip()))
            continue
        if END.match(line):
            if not inside:
                raise ValueError(f"{where}: SOLUTION END without BEGIN at line {lineno}")
            inside = False
            continue
        if not inside:
            out.append(line)
        elif STUDENT.match(line):
            out.append(indent + STUDENT.match(line).group(1))
    if inside:
        raise ValueError(f"{where}: SOLUTION BEGIN without END")
    return "\n".join(out)


def make_student_notebook(src_path: Path, dst_path: Path) -> tuple[int, int]:
    nb = nbformat.read(src_path, as_version=4)
    kept = []
    n_blocks = n_dropped = 0
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "markdown" and DROP_MARKDOWN in cell.source:
            n_dropped += 1
            continue
        if cell.cell_type != "code":
            # links to the solution notebook (Colab badge) point to the student notebook instead
            cell.source = cell.source.replace(f"solutions/{src_path.name}", f"notebooks/{dst_path.name}")
            kept.append(cell)
            continue
        if any(DROP_CELL.match(l) for l in cell.source.splitlines()):
            n_dropped += 1
            continue
        n_blocks += sum(1 for l in cell.source.splitlines() if BEGIN.match(l))
        cell.source = strip_source(cell.source, f"{src_path.name} cell {i}")
        cell.outputs = []
        cell.execution_count = None
        cell.metadata.pop("execution", None)
        kept.append(cell)
    nb.cells = kept
    # Do not leak the local kernel name into the student version.
    nb.metadata.pop("kernelspec", None)
    nb.metadata.pop("language_info", None)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, dst_path)
    return n_blocks, n_dropped


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("notebooks", nargs="*", type=Path, help="solution notebooks (default: all in solutions/)")
    p.add_argument("--out", type=Path, help="output path (only with a single input notebook)")
    args = p.parse_args(argv)

    sources = args.notebooks or sorted(SOLUTIONS_DIR.glob("*.ipynb"))
    if not sources:
        print(f"no notebooks found in {SOLUTIONS_DIR}", file=sys.stderr)
        return 1
    if args.out and len(sources) != 1:
        p.error("--out requires exactly one input notebook")

    for src in sources:
        dst = args.out or STUDENT_DIR / src.name.replace("_solution", "")
        n_blocks, n_dropped = make_student_notebook(src, dst)
        print(f"{src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}: "
              f"{n_blocks} solution block(s) stripped, {n_dropped} cell(s) dropped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
