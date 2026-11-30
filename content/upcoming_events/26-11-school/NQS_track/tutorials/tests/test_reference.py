"""Physics tests of the reference implementations against exact linear algebra."""

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from jax.flatten_util import ravel_pytree

from nqs_tutorial import exact, ising, reference

jax.config.update("jax_enable_x64", True)

L, J, H_FIELD = 4, 1.0, 0.7


def setup():
    params = reference.init_params(L, alpha=1, scale=0.3)
    configs = jnp.array(ising.all_configs(L))
    psi = np.array(jnp.exp(jax.vmap(reference.log_psi, in_axes=(None, 0))(params, configs)))
    return params, configs, psi / np.linalg.norm(psi)


def test_mean_local_energy_equals_exact_energy():
    params, configs, psi = setup()
    E_loc = jax.vmap(reference.local_energy, in_axes=(None, 0, None, None))(params, configs, J, H_FIELD)
    energy = np.sum(np.abs(psi) ** 2 * E_loc)
    np.testing.assert_allclose(energy, exact.expectation(ising.hamiltonian(L, J, H_FIELD), psi), atol=1e-12)


def test_residual_equals_direct_distance():
    """r^2 from S and F equals || P (sum_k theta_dot_k O_k psi + i H psi) ||^2 / Var(H)."""
    params, configs, psi = setup()
    weights = jnp.array(np.abs(psi) ** 2)
    O = reference.log_derivatives(params, configs)
    E_loc = jax.vmap(reference.local_energy, in_axes=(None, 0, None, None))(params, configs, J, H_FIELD)
    S, F, _, energy_variance = reference.tdvp_matrices(O, E_loc, weights)
    theta_dot = reference.solve_diagonal_shift(S, F, 1e-2)  # deliberately not the exact solution

    H = ising.hamiltonian(L, J, H_FIELD)
    delta = np.array(O @ theta_dot) * psi + 1j * (H @ psi)
    delta -= np.vdot(psi, delta) * psi  # project out psi (norm and phase)
    direct = np.linalg.norm(delta) ** 2 / energy_variance
    np.testing.assert_allclose(reference.tdvp_residual(S, F, theta_dot, energy_variance), direct, rtol=1e-10)


def test_steppers_converge_to_matrix_exponential():
    """Euler is first order, Heun second order: halving dt reduces the error by about 2 and 4."""
    A = np.random.default_rng(1).normal(size=(5, 5))
    theta = jnp.ones(5, dtype=complex)
    rhs = lambda theta: (-1j * A @ theta, {})
    expected = scipy.linalg.expm(-1j * A) @ np.ones(5)
    for step, order in [(reference.euler_step, 1), (reference.heun_step, 2)]:
        errors = [np.abs(reference.run_tdvp(rhs, theta, dt, 1.0, step=step)[0][-1] - expected).max() for dt in (1e-3, 5e-4)]
        assert abs(np.log2(errors[0] / errors[1]) - order) < 0.1


def test_tdvp_reproduces_exact_dynamics_for_large_network():
    """L = 6 with more parameters than Hilbert space dimensions: TDVP is exact up to integration error."""
    L6 = 6
    theta, unravel = ravel_pytree(reference.init_params(L6, alpha=2))
    configs = jnp.array(ising.all_configs(L6))

    def exact_weights(params):
        log_amplitudes = jax.vmap(reference.log_psi, in_axes=(None, 0))(params, configs)
        p = jnp.exp(2 * jnp.real(log_amplitudes - log_amplitudes.max()))
        return p / p.sum()

    def rhs(theta):
        params = unravel(theta)
        solve = lambda S, F: reference.solve_spectral_cutoff(S, F, 1e-8)
        return reference.tdvp_rhs(params, configs, exact_weights(params), 1.0, 1.0, solve)

    thetas, _ = reference.run_tdvp(jax.jit(rhs), theta, 0.0025, 1.0, step=reference.heun_step)

    state = lambda theta: np.array(jnp.exp(jax.vmap(reference.log_psi, in_axes=(None, 0))(unravel(theta), configs)))
    exact_final = exact.evolve(ising.hamiltonian(L6, 1.0, 1.0), state(thetas[0]), np.linspace(0, 1, 401))[-1]
    assert 1 - exact.fidelity(state(thetas[-1]), exact_final) < 1e-3


def test_validation_residual_vanishes_for_exact_theta_dot():
    """With more parameters than Hilbert space dimensions, the exact theta_dot has zero residual on any samples."""
    L4 = 4
    rng = np.random.default_rng(3)
    params = reference.init_params(L4, alpha=2, scale=0.3, seed=3)
    configs = jnp.array(ising.all_configs(L4))
    log_amplitudes = jax.vmap(reference.log_psi, in_axes=(None, 0))(params, configs)
    p = jnp.exp(2 * jnp.real(log_amplitudes)); p = p / p.sum()
    theta_dot, info = reference.tdvp_rhs(params, configs, p, J, H_FIELD, lambda S, F: reference.solve_spectral_cutoff(S, F, 1e-12))
    assert info["r2"] < 1e-10
    samples = configs[rng.integers(len(configs), size=7)]
    assert reference.validation_residual(params, theta_dot, samples, J, H_FIELD) < 1e-8


def test_checks_accept_the_references():
    from nqs_tutorial import checks

    names = ["log_psi", "log_psi_all", "local_energy", "log_derivatives", "tdvp_matrices", "solve_diagonal_shift", "tdvp_residual",
             "solve_spectral_cutoff", "tdvp_rhs", "euler_step", "heun_step", "run_tdvp", "validation_residual"]
    for name in names:
        getattr(checks, f"check_{name}")(getattr(reference, name))
