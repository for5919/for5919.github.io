"""Samplers for the Monte Carlo part.

Both samplers draw configurations sigma with probability |psi(sigma)|^2 / <psi|psi>.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def exact_sampling(log_psi_values, configs, n_samples, rng):
    """Draw n_samples configurations directly from |psi|^2.

    Needs psi on all configurations, so it only works for small systems.
    log_psi_values[n] is log psi(configs[n]).
    """
    log_prob = 2 * np.real(log_psi_values)
    prob = np.exp(log_prob - log_prob.max())
    prob /= prob.sum()
    indices = rng.choice(len(configs), size=n_samples, p=prob)
    return configs[indices]


@partial(jax.jit, static_argnames=("log_psi", "L", "n_chains", "n_sweeps", "n_burn"))
def metropolis_sampling(log_psi, params, L, key, n_chains, n_sweeps, n_burn):
    """Single spin-flip Metropolis, as in Session A (Task A2).

    log_psi(params, sigma) is the log amplitude of one configuration.
    A sweep consists of L proposals. Each chain records one sample per sweep after n_burn sweeps.
    Returns the samples, shape (n_chains * n_sweeps, L), and the acceptance rate.
    """

    def propose(carry, key):
        sigma, log_prob, n_accepted = carry
        key_site, key_accept = jax.random.split(key)
        proposal = sigma.at[jax.random.randint(key_site, (), 0, L)].multiply(-1)
        log_prob_proposal = 2 * jnp.real(log_psi(params, proposal))
        accept = jnp.log(jax.random.uniform(key_accept)) < log_prob_proposal - log_prob
        sigma = jnp.where(accept, proposal, sigma)
        log_prob = jnp.where(accept, log_prob_proposal, log_prob)
        return (sigma, log_prob, n_accepted + accept), None

    def sweep(carry, key):
        carry, _ = jax.lax.scan(propose, carry, jax.random.split(key, L))
        return carry, carry[0]  # record sigma after each sweep

    def chain(key):
        key_init, key_sweeps = jax.random.split(key)
        sigma = jax.random.choice(key_init, jnp.array([-1.0, 1.0]), (L,))
        carry = (sigma, 2 * jnp.real(log_psi(params, sigma)), 0)
        carry, samples = jax.lax.scan(sweep, carry, jax.random.split(key_sweeps, n_burn + n_sweeps))
        return samples[n_burn:], carry[2]

    samples, n_accepted = jax.vmap(chain)(jax.random.split(key, n_chains))
    acceptance = n_accepted.sum() / (n_chains * (n_burn + n_sweeps) * L)
    return samples.reshape(n_chains * n_sweeps, L), acceptance
