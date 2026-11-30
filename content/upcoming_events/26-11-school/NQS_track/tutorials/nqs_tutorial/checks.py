"""Checks for the exercises: compare a student function with the reference on random input.

The notebook calls the student functions inside jax.jit and jax.vmap, so the checks do the same.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from nqs_tutorial import reference

L, ALPHA, J, H_FIELD = 4, 1, 1.0, 0.7  # small test system
N_CONFIGS = 10


# ---------------------------------------------------------------- random test input

def random_params(seed=0):
    return reference.init_params(L, ALPHA, scale=0.3, seed=seed)


def random_theta():
    return ravel_pytree(random_params())[0]


def random_configs(seed=1):
    return jnp.array(np.random.default_rng(seed).choice([-1.0, 1.0], size=(N_CONFIGS, L)))


def random_weights(seed=2):
    weights = np.random.default_rng(seed).random(N_CONFIGS)
    return jnp.array(weights / weights.sum())


def random_E_loc(seed=3):
    rng = np.random.default_rng(seed)
    return jnp.array(rng.normal(size=N_CONFIGS) + 1j * rng.normal(size=N_CONFIGS))


def random_S_and_F(seed=4):
    O = reference.log_derivatives(random_params(seed), random_configs(seed + 1))
    S, F, _, energy_variance = reference.tdvp_matrices(O, random_E_loc(seed), random_weights())
    return S, F, energy_variance


def linear_rhs(theta):
    """Test equation d theta / dt = -i A theta with a fixed random matrix A. info stores theta."""
    A = jnp.array(np.random.default_rng(5).normal(size=(theta.shape[0], theta.shape[0])))
    return -1j * A @ theta, {"theta": theta}


def compare(name, result, expected, atol=1e-10):
    result, expected = np.asarray(result), np.asarray(expected)
    if result.shape != expected.shape:
        raise AssertionError(f"{name}: result has shape {result.shape}, expected {expected.shape}")
    deviation = np.max(np.abs(result - expected))
    if deviation > atol:
        raise AssertionError(f"{name}: result deviates from the reference by {deviation:.2e}")
    print(f"{name}: correct")


# ---------------------------------------------------------------- checks, in notebook order

def check_log_psi(log_psi):
    params, configs = random_params(), random_configs()
    result = jax.jit(jax.vmap(log_psi, in_axes=(None, 0)))(params, configs)
    expected = jax.vmap(reference.log_psi, in_axes=(None, 0))(params, configs)
    # log psi is only defined up to multiples of 2 pi i, so compare exp(difference) with 1
    compare("log_psi", jnp.exp(result - expected), jnp.ones(N_CONFIGS))


def check_log_psi_all(log_psi_all):
    params, configs = random_params(), random_configs()
    expected = jax.vmap(reference.log_psi, in_axes=(None, 0))(params, configs)
    compare("log_psi_all", jnp.exp(log_psi_all(params, configs) - expected), jnp.ones(N_CONFIGS))


def check_local_energy(local_energy):
    params, configs = random_params(), random_configs()
    result = jax.jit(jax.vmap(local_energy, in_axes=(None, 0, None, None)))(params, configs, J, H_FIELD)
    expected = jax.vmap(reference.local_energy, in_axes=(None, 0, None, None))(params, configs, J, H_FIELD)
    compare("local_energy", result, expected)


def check_log_derivatives(log_derivatives):
    params, configs = random_params(), random_configs()
    compare("log_derivatives", jax.jit(log_derivatives)(params, configs), reference.log_derivatives(params, configs))


def check_tdvp_matrices(tdvp_matrices):
    O = reference.log_derivatives(random_params(), random_configs())
    E_loc, weights = random_E_loc(), random_weights()
    results = jax.jit(tdvp_matrices)(O, E_loc, weights)
    expected = reference.tdvp_matrices(O, E_loc, weights)
    for name, result, expected_result in zip(["S", "F", "energy", "energy_variance"], results, expected):
        compare(f"tdvp_matrices: {name}", result, expected_result)


def check_solve_diagonal_shift(solve_diagonal_shift):
    S, F, _ = random_S_and_F()
    compare("solve_diagonal_shift", jax.jit(solve_diagonal_shift)(S, F, 1e-3),
            reference.solve_diagonal_shift(S, F, 1e-3), atol=1e-8)


def check_tdvp_residual(tdvp_residual):
    S, F, energy_variance = random_S_and_F()
    theta_dot = reference.solve_diagonal_shift(S, F, 1e-3)
    compare("tdvp_residual", jax.jit(tdvp_residual)(S, F, theta_dot, energy_variance),
            reference.tdvp_residual(S, F, theta_dot, energy_variance), atol=1e-8)


def check_tdvp_rhs(tdvp_rhs):
    params, configs, weights = random_params(), random_configs(), random_weights()
    solve = lambda S, F: reference.solve_diagonal_shift(S, F, 1e-3)
    theta_dot, info = jax.jit(lambda params: tdvp_rhs(params, configs, weights, J, H_FIELD, solve))(params)
    expected_theta_dot, expected_info = reference.tdvp_rhs(params, configs, weights, J, H_FIELD, solve)
    compare("tdvp_rhs: theta_dot", theta_dot, expected_theta_dot, atol=1e-8)
    for key in expected_info:
        compare(f"tdvp_rhs: info['{key}']", info[key], expected_info[key], atol=1e-8)


def check_step(step, name):
    theta = random_theta()
    new_theta, info = step(linear_rhs, theta, 0.1)
    expected_theta, _ = getattr(reference, name)(linear_rhs, theta, 0.1)
    compare(name, new_theta, expected_theta)
    compare(f"{name}: info belongs to the current theta", info["theta"], theta)


def check_euler_step(euler_step):
    check_step(euler_step, "euler_step")


def check_heun_step(heun_step):
    check_step(heun_step, "heun_step")


def check_run_tdvp(run_tdvp):
    thetas, infos = run_tdvp(linear_rhs, random_theta(), 0.1, 0.5)
    if len(thetas) != 6 or len(infos) != 5:
        raise AssertionError("run_tdvp: expected 6 parameter vectors and 5 infos for 5 steps")
    expected_thetas, _ = reference.run_tdvp(linear_rhs, random_theta(), 0.1, 0.5)
    compare("run_tdvp", jnp.stack(thetas), jnp.stack(expected_thetas))


def check_solve_spectral_cutoff(solve_spectral_cutoff):
    S, F, _ = random_S_and_F()
    compare("solve_spectral_cutoff", jax.jit(solve_spectral_cutoff)(S, F, 1e-3),
            reference.solve_spectral_cutoff(S, F, 1e-3), atol=1e-8)


def check_validation_residual(validation_residual):
    params, samples = random_params(), random_configs()
    S, F, _ = random_S_and_F()
    theta_dot = reference.solve_diagonal_shift(S, F, 1e-3)
    compare("validation_residual", jax.jit(validation_residual)(params, theta_dot, samples, J, H_FIELD),
            reference.validation_residual(params, theta_dot, samples, J, H_FIELD), atol=1e-8)
