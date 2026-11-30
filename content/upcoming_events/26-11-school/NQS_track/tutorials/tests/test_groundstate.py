"""Tests for Sessions A and B (ground states): the helper module notebooks/nqs_helpers.py and the
student notebooks generated from solutions/session_{A,B}_solution.ipynb."""

import ast
import itertools
import sys
from pathlib import Path

import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))
sys.path.insert(0, str(ROOT / "scripts"))

import nqs_helpers as nh  # noqa: E402
from make_student_notebook import make_student_notebook  # noqa: E402

from nqs_tutorial import ising  # noqa: E402

GROUNDSTATE_SOLUTIONS = ["session_A_solution.ipynb", "session_B_solution.ipynb"]


def test_spin_basis_matches_nqs_tutorial():
    """nqs_helpers uses the same basis order as nqs_tutorial.ising (row 0 = all +1)."""
    for L in [3, 5]:
        configs = nh.all_configs(L)
        np.testing.assert_array_equal(configs, ising.all_configs(L))
        np.testing.assert_array_equal(configs, np.array(list(itertools.product([1, -1], repeat=L)), dtype=float))
        np.testing.assert_array_equal(np.asarray(nh.config_index(configs)), np.arange(2**L))


def test_tfi_hamiltonian_matches_nqs_tutorial():
    for L, J, h in [(4, 1.0, 0.7), (6, 0.8, 1.3)]:
        np.testing.assert_allclose(nh.tfi_hamiltonian(L, J, h).toarray(), ising.hamiltonian(L, J, h).toarray())


def test_tfi_exact_energy_matches_ed():
    for L, J, h in [(8, 1.0, 0.5), (8, 1.0, 1.0), (10, 0.7, 1.3)]:
        E0, psi = nh.tfi_ed(L, J, h)
        assert abs(E0 - nh.tfi_exact_energy(L, J, h)) < 1e-9
        assert psi.min() > -1e-12  # Perron-Frobenius: chosen non-negative


def test_assemble_hamiltonian_on_spin_basis():
    """assemble_hamiltonian accepts a basis in any order (the spin basis is not sorted by code)."""
    import jax.numpy as jnp
    L, J, h = 6, 1.0, 0.6

    def connected_tfi(sigma):
        flipped = sigma * (1 - 2 * jnp.eye(L))
        diagonal = -J * jnp.sum(sigma * jnp.roll(sigma, -1))
        return jnp.vstack([sigma, flipped]), jnp.concatenate([jnp.array([diagonal]), jnp.full(L, -h)])

    H = nh.assemble_hamiltonian(connected_tfi, nh.all_configs(L))
    assert abs(H - nh.tfi_hamiltonian(L, J, h)).max() < 1e-14


def test_tv_reference_energies():
    for V, E in nh.TV_REFERENCE_4x4_N5.items():
        assert abs(nh.tv_ed_energy(4, 4, 5, 1.0, V) - E) < 1e-5, V


def _student_cells(tmp_path):
    for name in GROUNDSTATE_SOLUTIONS:
        dst = tmp_path / name.replace("_solution", "")
        make_student_notebook(ROOT / "solutions" / name, dst)
        nb = nbformat.read(dst, as_version=4)
        for k, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                yield dst.name, k, cell.source


def test_student_code_parses(tmp_path):
    """The student code (stubs and skeleton lines) must be valid Python."""
    for name, k, source in _student_cells(tmp_path):
        code = "\n".join(l for l in source.splitlines() if not l.lstrip().startswith(("%", "!")))
        try:
            ast.parse(code)
        except SyntaxError as err:
            raise AssertionError(f"{name}, cell {k}: student code does not parse: {err}") from None


def test_optional_tasks_do_not_stop_run_all(tmp_path):
    """An optional task must not raise in the student notebook, or "Run all" stops before the next core task."""
    for name, k, source in _student_cells(tmp_path):
        if "(optional)" in source:
            assert "raise NotImplementedError" not in source, f"{name}, cell {k}: optional task raises"
