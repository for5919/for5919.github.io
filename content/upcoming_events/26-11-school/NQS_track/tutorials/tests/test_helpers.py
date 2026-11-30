"""Tests for the exact reference in nqs_tutorial."""

import numpy as np

from nqs_tutorial import exact, ising

SX = np.array([[0, 1], [1, 0]])
SZ = np.array([[1, 0], [0, -1]])


def _site_operator(op, i, L):
    """Kronecker product with op on site i and identities elsewhere."""
    out = np.array([[1.0]])
    for j in range(L):
        out = np.kron(out, op if j == i else np.eye(2))
    return out


def test_hamiltonian_matches_kronecker_construction():
    L, J, h = 4, 1.0, 0.7
    H = sum(-J * _site_operator(SZ, i, L) @ _site_operator(SZ, (i + 1) % L, L) for i in range(L))
    H = H + sum(-h * _site_operator(SX, i, L) for i in range(L))
    np.testing.assert_allclose(ising.hamiltonian(L, J, h).toarray(), H)


def test_config_index_matches_all_configs():
    configs = ising.all_configs(5)
    assert [ising.config_index(s) for s in configs] == list(range(len(configs)))


def test_evolve_conserves_energy():
    L = 6
    H = ising.hamiltonian(L, 1.0, 0.5)
    psi0 = np.ones(2**L)
    states = exact.evolve(H, psi0, np.linspace(0, 2, 21))
    energies = [exact.expectation(H, psi) for psi in states]
    np.testing.assert_allclose(energies, energies[0], atol=1e-10)


def test_samplers_reproduce_born_distribution():
    import jax
    from nqs_tutorial import reference, sampling

    jax.config.update("jax_enable_x64", True)
    L = 4
    rng = np.random.default_rng(0)
    params = reference.init_params(L, alpha=1, scale=0.5)
    configs = ising.all_configs(L)
    log_psi_values = np.array([reference.log_psi(params, s) for s in configs])
    prob = np.abs(np.exp(log_psi_values)) ** 2
    prob /= prob.sum()

    def histogram(samples):
        counts = np.bincount([ising.config_index(s) for s in samples], minlength=2**L)
        return counts / counts.sum()

    exact_samples = sampling.exact_sampling(log_psi_values, configs, 20000, rng)
    metropolis_samples, acceptance = sampling.metropolis_sampling(
        reference.log_psi, params, L, jax.random.PRNGKey(0), n_chains=50, n_sweeps=200, n_burn=20)
    assert metropolis_samples.shape == (50 * 200, L) and 0 < acceptance < 1
    np.testing.assert_allclose(histogram(exact_samples), prob, atol=0.02)
    np.testing.assert_allclose(histogram(metropolis_samples), prob, atol=0.03)


def test_free_fermion_sx_matches_exact_evolution():
    times = np.linspace(0, 2, 21)
    for L, h in [(6, 1.0), (8, 0.5), (8, 2.0)]:
        sx = ising.sx_matrix(L)
        states = exact.evolve(ising.hamiltonian(L, 1.0, h), np.ones(2**L), times)
        np.testing.assert_allclose(exact.sx_free_fermions(L, 1.0, h, times), [exact.expectation(sx, psi) for psi in states], atol=1e-12)
