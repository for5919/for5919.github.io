"""Transverse-field Ising chain with periodic boundaries.

    H = -J sum_i sz_i sz_{i+1} - h sum_i sx_i

A configuration sigma is an array of L entries +1 or -1 (eigenvalues of sz).
The basis vector with index n corresponds to all_configs(L)[n].
"""

import itertools

import numpy as np
import scipy.sparse as sp


def all_configs(L):
    """All 2^L configurations as an array of shape (2^L, L) with entries +1 or -1."""
    return np.array(list(itertools.product([1, -1], repeat=L)), dtype=float)


def config_index(sigma):
    """Index of configuration sigma in all_configs (+1 -> bit 0, -1 -> bit 1)."""
    bits = (1 - np.asarray(sigma)) // 2
    return int(bits @ 2 ** np.arange(len(bits) - 1, -1, -1))


def sx_matrix(L):
    """Sparse matrix of the mean transverse magnetization (1/L) sum_i sx_i."""
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    total = sp.csr_matrix((2**L, 2**L))
    for i in range(L):
        # identity on sites 0..i-1, sx on site i, identity on sites i+1..L-1
        # (site 0 is the leftmost factor, as in all_configs)
        total += sp.kron(sp.kron(sp.identity(2**i), sx), sp.identity(2 ** (L - i - 1)))
    return (total / L).tocsr()


def hamiltonian(L, J, h):
    """Sparse Hamiltonian matrix of the chain."""
    configs = all_configs(L)
    zz = np.sum(configs * np.roll(configs, -1, axis=1), axis=1)  # sum_i sigma_i sigma_{i+1}
    diagonal = sp.diags(-J * zz)
    return (diagonal - h * L * sx_matrix(L)).tocsr()
