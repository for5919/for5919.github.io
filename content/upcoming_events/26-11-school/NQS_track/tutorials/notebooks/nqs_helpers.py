"""Helper module for the NQS ground-state tutorial (MLCQS Winter School 2026, Erlangen).

You do not need to read or change this file. It provides exact reference results (exact
diagonalization, free-fermion formulas), lattices, plotting and checks, so that the notebooks
can focus on the variational Monte Carlo (VMC) code that you write yourself.

Conventions
-----------
Spins (Session A)
    A configuration is sigma = (sigma_0, ..., sigma_{L-1}) with sigma_i in {-1, +1}.
    Basis index: k = sum_i b_i 2^(L-1-i) with b_i = (1 - sigma_i)/2 (+1 -> bit 0, -1 -> bit 1),
    i.e. site 0 is the most significant bit and index 0 is the all-up configuration.
    ``all_configs(L)[k]`` is the configuration with index k. This is the same convention as
    ``nqs_tutorial.ising`` in Session C.
    Couplings are passed in the order in which they appear in H, without defaults:
    ``tfi_hamiltonian(L, J, h)``, ``tv_hamiltonian(Lx, Ly, N, t, V)``.
Fermions (Session B)
    A configuration is an occupation vector n = (n_0, ..., n_{L-1}) with n_i in {0, 1}.
    Sites of the Lx x Ly lattice are ordered row-major, i = x + Lx * y. This is also the
    Jordan-Wigner ordering. The hopping sign is (-1)^(number of occupied sites strictly between
    i and j in this ordering).
"""

from itertools import combinations

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

jax.config.update("jax_enable_x64", True)

__all__ = [
    # spins / TFI chain
    "all_configs", "config_index", "tfi_hamiltonian", "tfi_ed", "tfi_exact_energy",
    "tfi_ed_observables",
    # fermions / t-V model
    "square_lattice_bonds", "tv_basis", "tv_hamiltonian", "tv_ed_energy", "assemble_hamiltonian",
    "fermi_sea_orbitals", "TV_REFERENCE_4x4_N5",
    # generic
    "exact_probabilities", "exact_energy", "check_sampler", "check_close", "plot_training",
]


# =============================================================================
# Generic tools
# =============================================================================
def _codes(configs):
    """Integer code of (a batch of) configurations; works for spins (+-1) and occupations (0/1)."""
    x = (np.asarray(configs) > 0).astype(np.int64)
    L = x.shape[-1]
    return x @ (2 ** np.arange(L - 1, -1, -1, dtype=np.int64))


def exact_probabilities(log_psi_values):
    """Born probabilities p = |psi|^2 / sum |psi|^2 from log-amplitudes on a full basis."""
    lp = np.asarray(log_psi_values)
    w = np.exp(2 * (lp.real - lp.real.max()))
    return w / w.sum()


def exact_energy(log_psi_values, H):
    """<psi|H|psi> / <psi|psi> for a state given by its log-amplitudes on the full basis of H."""
    lp = np.asarray(log_psi_values)
    psi = np.exp(lp - lp.real.max())
    return float(np.real(np.vdot(psi, H @ psi) / np.vdot(psi, psi)))


def check_close(name, value, reference, tol):
    """Print a comparison and raise an AssertionError if |value - reference| > tol."""
    value, reference = float(np.real(value)), float(np.real(reference))
    ok = abs(value - reference) <= tol
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {value:.8f}  (reference {reference:.8f}, |diff| = "
          f"{abs(value - reference):.2e}, tolerance {tol:.0e})")
    assert ok, f"{name} differs from the reference by more than {tol}"


def check_sampler(samples, basis, log_psi_values, n_show=40, ax=None):
    """Compare the empirical distribution of `samples` with the exact |psi|^2 on `basis`.

    Prints the total-variation distance TV = 1/2 sum |p_emp - p_exact| and the value that is
    expected from statistical noise alone for independent samples. Plots the `n_show` most likely
    configurations. Returns TV.
    """
    samples = np.asarray(samples)
    p = exact_probabilities(log_psi_values)
    codes_basis = _codes(basis)
    order = np.argsort(codes_basis)
    pos = np.searchsorted(codes_basis[order], _codes(samples))
    if np.any(pos >= len(order)) or np.any(codes_basis[order][np.minimum(pos, len(order) - 1)]
                                           != _codes(samples)):
        raise ValueError("Some samples are not in the basis (e.g. wrong particle number).")
    idx = order[pos]
    M = len(samples)
    p_emp = np.bincount(idx, minlength=len(p)) / M
    tv = 0.5 * np.abs(p_emp - p).sum()
    tv_noise = 0.5 * np.sqrt(2 / np.pi) * np.sqrt(p * (1 - p) / M).sum()
    print(f"{M} samples: total-variation distance {tv:.4f} "
          f"(pure statistical noise for independent samples: ~{tv_noise:.4f})")

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    top = np.argsort(p)[::-1][:n_show]
    x = np.arange(len(top))
    ax.bar(x - 0.2, p[top], width=0.4, label=r"exact $|\psi|^2$")
    ax.bar(x + 0.2, p_emp[top], width=0.4, label="samples")
    ax.set_xlabel(f"configuration (the {len(top)} most likely)")
    ax.set_ylabel("probability")
    ax.legend()
    return tv


def plot_training(history, E_exact=None, label=None, axes=None, window=20):
    """Plot a VMC run: energy, relative error and Var(E_loc) vs. iteration.

    history : dict with lists/arrays "E" (mean local energy) and "var" (variance of E_loc).
    Call it several times with the returned `axes` to overlay runs. Thin lines are the raw data,
    thick lines a running mean over `window` iterations.
    """
    E = np.asarray(history["E"], dtype=float)
    var = np.asarray(history["var"], dtype=float)
    it = np.arange(len(E))
    if axes is None:
        _, axes = plt.subplots(1, 3 if E_exact is not None else 2, figsize=(13, 3.4))

    def smooth(y):
        w = min(window, len(y))
        return np.convolve(y, np.ones(w) / w, mode="valid"), it[w - 1:]

    line, = axes[0].plot(it, E, lw=0.6, alpha=0.5)
    c = line.get_color()
    ys, xs = smooth(E)
    axes[0].plot(xs, ys, color=c, lw=1.8, label=label)
    axes[0].set_ylabel(r"$\bar E$")
    if E_exact is not None:
        axes[0].axhline(E_exact, color=c, ls="--", lw=1)
        rel = np.abs(E - E_exact) / abs(E_exact)
        axes[1].semilogy(it, rel, color=c, lw=0.6, alpha=0.5)
        ys, xs = smooth(rel)
        axes[1].semilogy(xs, ys, color=c, lw=1.8, label=label)
        axes[1].set_ylabel(r"$|\bar E - E_0| / |E_0|$")
    axes[-1].semilogy(it, var, color=c, lw=0.6, alpha=0.5)
    ys, xs = smooth(var)
    axes[-1].semilogy(xs, ys, color=c, lw=1.8, label=label)
    axes[-1].set_ylabel(r"Var$(E_{\rm loc})$")
    for ax in axes:
        ax.set_xlabel("iteration")
    if label is not None:
        axes[0].legend()
    plt.tight_layout()
    return axes


# =============================================================================
# Session A: transverse-field Ising chain  H = -J sum_i s^z_i s^z_{i+1} - h sum_i s^x_i  (PBC)
# =============================================================================
def all_configs(L):
    """All 2^L spin configurations as a float array of shape (2^L, L) with entries +-1.

    Row k has basis index k (see module docstring): row 0 is (+1, ..., +1), row 1 is (+1, ..., +1, -1).
    """
    k = np.arange(2 ** L)
    bits = (k[:, None] >> np.arange(L - 1, -1, -1)) & 1
    return (1 - 2 * bits).astype(np.float64)


def config_index(sigma):
    """Index of a spin configuration in all_configs (or of a batch, shape (..., L)). Works inside jit/vmap."""
    sigma = jnp.asarray(sigma)
    L = sigma.shape[-1]
    bits = (sigma < 0).astype(jnp.int64)
    return jnp.sum(bits * 2 ** jnp.arange(L - 1, -1, -1), axis=-1)


def tfi_hamiltonian(L, J, h):
    """Sparse TFI Hamiltonian (PBC) in the sigma^z basis, shape (2^L, 2^L)."""
    D = 2 ** L
    configs = all_configs(L)
    diag = -J * np.sum(configs * np.roll(configs, -1, axis=1), axis=1)
    k = np.arange(D)
    rows, cols, vals = [k], [k], [diag]
    for i in range(L):
        rows.append(k)
        cols.append(k ^ (1 << (L - 1 - i)))      # flip spin i
        vals.append(np.full(D, -h, dtype=float))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(D, D))


def tfi_ed(L, J, h):
    """Exact ground state of the TFI chain (L <= 20 or so).

    Returns (E0, psi0) with psi0 normalized and chosen non-negative (Perron-Frobenius).
    """
    H = tfi_hamiltonian(L, J, h)
    if L <= 10:
        E, V = np.linalg.eigh(H.toarray())
    else:
        E, V = spla.eigsh(H, k=2, which="SA", tol=1e-12)
        o = np.argsort(E)
        E, V = E[o], V[:, o]
    psi = V[:, 0]
    psi = psi * np.sign(psi.sum())
    return float(E[0]), psi


def tfi_exact_energy(L, J, h):
    """Exact ground-state energy of the TFI chain with PBC for even L (free-fermion solution)."""
    assert L % 2 == 0, "the formula holds for even L"
    k = np.pi * (2 * np.arange(L) - L + 1) / L
    return float(-np.sum(np.sqrt(J ** 2 + h ** 2 - 2 * J * h * np.cos(k))))


def tfi_ed_observables(L, J, h):
    """Exact ground-state observables of the TFI chain from ED.

    Returns a dict with
        "E0"   : ground-state energy
        "sx"   : <sigma^x_i>                     (same for all i)
        "mz2"  : <M_z^2>,  M_z = (1/L) sum_i sigma^z_i
        "corr" : C(r) = <sigma^z_i sigma^z_{i+r}>  for r = 0, ..., L-1
    """
    E0, psi = tfi_ed(L, J, h)
    configs = all_configs(L)
    p = psi ** 2
    k = np.arange(2 ** L)
    sx = float(psi @ psi[k ^ (1 << (L - 1))])
    corr = np.array([p @ (configs[:, 0] * configs[:, r]) for r in range(L)])
    mz2 = float(p @ configs.mean(axis=1) ** 2)
    return {"E0": E0, "sx": sx, "mz2": mz2, "corr": corr}


# =============================================================================
# Session B: spinless fermions, t-V model on an Lx x Ly square lattice with PBC
#   H = -t sum_<ij> (c_i^dag c_j + h.c.) + V sum_<ij> n_i n_j
# =============================================================================
TV_REFERENCE_4x4_N5 = {0.0: -12.0, 1.0: -10.24065, 2.0: -8.86692, 4.0: -6.85901, 8.0: -4.62953}
"""ED ground-state energies of the t-V model, 4x4 PBC, N=5, t=1, keyed by V."""


def square_lattice_bonds(Lx, Ly):
    """Nearest-neighbour bonds of the Lx x Ly square lattice with PBC.

    Returns an int array of shape (n_bonds, 2). Each row (i, j) has i < j in the row-major
    ordering i = x + Lx * y. For 4x4 there are 32 bonds.
    """
    bonds = set()
    for y in range(Ly):
        for x in range(Lx):
            i = x + Lx * y
            for dx, dy in [(1, 0), (0, 1)]:
                j = (x + dx) % Lx + Lx * ((y + dy) % Ly)
                if i != j:
                    bonds.add((min(i, j), max(i, j)))
    return np.array(sorted(bonds), dtype=np.int64)


def tv_basis(L, N):
    """All occupation vectors with N particles on L sites, shape (binom(L, N), L), sorted by code."""
    rows = []
    for occ in combinations(range(L), N):
        n = np.zeros(L)
        n[list(occ)] = 1
        rows.append(n)
    basis = np.array(rows)
    return basis[np.argsort(_codes(basis))]


def tv_hamiltonian(Lx, Ly, N, t, V, fermionic=True):
    """Reference sparse t-V Hamiltonian on the N-particle basis `tv_basis(Lx*Ly, N)`.

    With fermionic=False the Jordan-Wigner signs are dropped (hard-core bosons).
    """
    L = Lx * Ly
    bonds = square_lattice_bonds(Lx, Ly)
    basis = tv_basis(L, N).astype(np.int64)
    codes = _codes(basis)
    index = {c: a for a, c in enumerate(codes)}
    rows, cols, vals = [], [], []
    for a, n in enumerate(basis):
        rows.append(a)
        cols.append(a)
        vals.append(V * sum(n[i] * n[j] for i, j in bonds))
        for i, j in bonds:
            if n[i] != n[j]:
                m = n.copy()
                m[i], m[j] = n[j], n[i]
                sign = (-1) ** int(n[i + 1:j].sum()) if fermionic else 1
                rows.append(a)
                cols.append(index[int(_codes(m))])
                vals.append(-t * sign)
    D = len(basis)
    return sp.csr_matrix((vals, (rows, cols)), shape=(D, D))


def tv_ed_energy(Lx, Ly, N, t, V, fermionic=True):
    """Ground-state energy of the t-V model from ED."""
    H = tv_hamiltonian(Lx, Ly, N, t, V, fermionic)
    E = spla.eigsh(H, k=1, which="SA", tol=1e-12)[0]
    return float(E[0])


def assemble_hamiltonian(hamiltonian, basis):
    """Build the sparse Hamiltonian matrix from a connected-elements function.

    hamiltonian(sigma) -> (connected, elements) with shapes (K, L) and (K,), for one configuration,
    such that <sigma|H|connected[k]> = elements[k]. Entries with elements == 0 are ignored; repeated
    entries are summed. Row and column a of the result belong to basis[a].
    """
    basis = np.asarray(basis)
    connected, elements = jax.jit(jax.vmap(hamiltonian))(jnp.asarray(basis))
    connected, elements = np.asarray(connected), np.asarray(elements)
    D, K, L = connected.shape
    codes_basis = _codes(basis)
    order = np.argsort(codes_basis)
    codes_sorted = codes_basis[order]
    codes_conn = _codes(connected.reshape(-1, L))
    elements = elements.reshape(-1)
    rows = np.repeat(np.arange(D), K)
    nz = elements != 0
    pos = np.searchsorted(codes_sorted, codes_conn[nz])
    valid = (pos < D) & (codes_sorted[np.minimum(pos, D - 1)] == codes_conn[nz])
    if not np.all(valid):
        bad = connected.reshape(-1, L)[nz][~valid][0]
        raise ValueError(f"hamiltonian produced a configuration outside the basis, e.g. {bad} "
                         "(wrong particle number?)")
    return sp.csr_matrix((elements[nz], (rows[nz], order[pos])), shape=(D, D))


def fermi_sea_orbitals(Lx, Ly, N):
    """The N lowest single-particle orbitals of the hopping term (t > 0, real), shape (Lx*Ly, N).

    For a closed shell (e.g. N = 5 on 4x4) the Slater determinant of these orbitals is the exact
    ground state at V = 0.
    """
    L = Lx * Ly
    T = np.zeros((L, L))
    for i, j in square_lattice_bonds(Lx, Ly):
        T[i, j] = T[j, i] = -1.0
    eps, U = np.linalg.eigh(T)
    if N < L and abs(eps[N] - eps[N - 1]) < 1e-10:
        print(f"Warning: N={N} is not a closed shell; the Fermi sea is degenerate.")
    return U[:, :N]
