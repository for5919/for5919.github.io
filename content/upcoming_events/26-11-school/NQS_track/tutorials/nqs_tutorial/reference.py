"""Reference implementations of all exercises, in notebook order.

If you are stuck on an exercise, import the corresponding function from here and continue,
e.g. `from nqs_tutorial.reference import log_psi`.
"""

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree


# ---------------------------------------------------------------- Section 2: RBM and local energy

def init_params(L, alpha, scale=0.01, seed=0):
    """Small random complex RBM parameters {a, b, W} with alpha * L hidden units."""
    n_hidden = alpha * L
    n_params = L + n_hidden + n_hidden * L
    key_real, key_imag = jax.random.split(jax.random.PRNGKey(seed))
    theta = scale * (jax.random.normal(key_real, (n_params,)) + 1j * jax.random.normal(key_imag, (n_params,)))
    return {"a": theta[:L], "b": theta[L:L + n_hidden], "W": theta[L + n_hidden:].reshape(n_hidden, L)}


def log_psi(params, sigma):
    """log psi(sigma) of an RBM for one configuration sigma of shape (L,).

    params is a dict of complex arrays: a of shape (L,), b of shape (alpha*L,), W of shape (alpha*L, L).
    Returns one complex number.
    """
    return params["a"] @ sigma + jnp.sum(jnp.log(jnp.cosh(params["b"] + params["W"] @ sigma)))


log_psi_all = jax.jit(jax.vmap(log_psi, in_axes=(None, 0)))  # log psi for configs of shape (n_configs, L)


def connected_tfi(sigma, J, h):
    """Configurations sigma' with <sigma|H|sigma'> != 0, shape (L+1, L), and the matrix elements, shape (L+1,)."""
    L = sigma.shape[0]
    flipped = sigma * (1 - 2 * jnp.eye(L))  # row i is sigma with spin i flipped
    connected = jnp.vstack([sigma, flipped])
    diagonal = -J * jnp.sum(sigma * jnp.roll(sigma, -1))
    elements = jnp.concatenate([jnp.array([diagonal]), jnp.full(L, -h)])
    return connected, elements


def local_energy(params, sigma, J, h):
    """E_loc(sigma) = <sigma|H|psi> / <sigma|psi> for one configuration sigma."""
    connected, elements = connected_tfi(sigma, J, h)
    log_psi_connected = jax.vmap(log_psi, in_axes=(None, 0))(params, connected)
    return jnp.sum(elements * jnp.exp(log_psi_connected - log_psi(params, sigma)))


# ---------------------------------------------------------------- Section 3: TDVP equation

def log_derivatives(params, configs):
    """O_k(sigma) = d log psi(sigma) / d theta_k for all configurations.

    configs has shape (n_configs, L).
    Returns a complex array of shape (n_configs, n_params). The parameter order is that of ravel_pytree(params).
    """
    gradients = jax.vmap(jax.grad(log_psi, holomorphic=True), in_axes=(None, 0))(params, configs)
    return jax.vmap(lambda gradient: ravel_pytree(gradient)[0])(gradients)


def tdvp_matrices(O, E_loc, weights):
    """Quantum geometric tensor S, force F, energy and energy variance.

    O has shape (n_configs, n_params). E_loc and weights have shape (n_configs,). The weights sum to one.
    Returns (S, F, energy, energy_variance): S of shape (n_params, n_params), F of shape (n_params,)
    and two real numbers.
    """
    O_centered = O - weights @ O
    energy = weights @ E_loc
    E_centered = E_loc - energy
    S = O_centered.conj().T @ (weights[:, None] * O_centered)
    F = O_centered.conj().T @ (weights * E_centered)
    energy_variance = weights @ jnp.abs(E_centered) ** 2
    return S, F, jnp.real(energy), energy_variance


def solve_diagonal_shift(S, F, shift):
    """Solve (S + shift * 1) theta_dot = -i F. Returns theta_dot, shape (n_params,)."""
    return jnp.linalg.solve(S + shift * jnp.eye(S.shape[0]), -1j * F)


def tdvp_residual(S, F, theta_dot, energy_variance):
    """Relative TDVP error r^2 = ||delta||^2 / Var(H) of theta_dot. Valid for any theta_dot.

    Returns one real number.
    """
    distance = energy_variance + jnp.real(theta_dot.conj() @ S @ theta_dot) - 2 * jnp.imag(theta_dot.conj() @ F)
    return distance / energy_variance


# ---------------------------------------------------------------- Section 4: time evolution

def tdvp_rhs(params, configs, weights, J, h, solve):
    """Right-hand side of the equation of motion at params.

    solve(S, F) returns theta_dot.
    Returns (theta_dot, info): the flat vector theta_dot and a dict of diagnostics.
    """
    O = log_derivatives(params, configs)
    E_loc = jax.vmap(local_energy, in_axes=(None, 0, None, None))(params, configs, J, h)
    S, F, energy, energy_variance = tdvp_matrices(O, E_loc, weights)
    theta_dot = solve(S, F)
    r2 = tdvp_residual(S, F, theta_dot, energy_variance)
    info = {"energy": energy, "r2": r2, "S_eigenvalues": jnp.linalg.eigvalsh(S)}
    return theta_dot, info


def euler_step(rhs, theta, dt):
    """One explicit Euler step of size dt.

    rhs(theta) returns (theta_dot, info).
    Returns (theta_new, info): the updated flat vector and the info of rhs at the old theta.
    """
    theta_dot, info = rhs(theta)
    return theta + dt * theta_dot, info


def run_tdvp(rhs, theta, dt, t_final, step=euler_step):
    """Integrate from t = 0 to t_final with step(rhs, theta, dt).

    Returns (thetas, infos): the list of theta at all n_steps + 1 times and the list of the n_steps infos.
    """
    n_steps = int(round(t_final / dt))
    thetas, infos = [theta], []
    for _ in range(n_steps):
        theta, info = step(rhs, theta, dt)
        thetas.append(theta)
        infos.append(info)
    return thetas, infos


def heun_step(rhs, theta, dt):
    """One Heun step (second order) of size dt.

    rhs(theta) returns (theta_dot, info).
    Returns (theta_new, info): the updated flat vector and the info of rhs at the old theta.
    """
    k1, info = rhs(theta)
    k2, _ = rhs(theta + dt * k1)
    return theta + dt / 2 * (k1 + k2), info


# ---------------------------------------------------------------- Section 5: spectral cutoff

def solve_spectral_cutoff(S, F, cutoff):
    """Solve S theta_dot = -i F, discarding eigenvalues below cutoff * largest eigenvalue.

    Returns theta_dot, shape (n_params,).
    """
    eigenvalues, V = jnp.linalg.eigh(S)
    keep = eigenvalues > cutoff * eigenvalues[-1]
    inverse_eigenvalues = jnp.where(keep, 1 / eigenvalues, 0)
    return V @ (inverse_eigenvalues * (V.conj().T @ (-1j * F)))


# ---------------------------------------------------------------- Section 7: Monte Carlo

def validation_residual(params, theta_dot, samples, J, h):
    """r^2 of theta_dot, estimated on samples that were not used to compute theta_dot.

    Returns one real number.
    """
    O = log_derivatives(params, samples)
    E_loc = jax.vmap(local_energy, in_axes=(None, 0, None, None))(params, samples, J, h)
    weights = jnp.full(samples.shape[0], 1 / samples.shape[0])
    S, F, _, energy_variance = tdvp_matrices(O, E_loc, weights)
    return tdvp_residual(S, F, theta_dot, energy_variance)
