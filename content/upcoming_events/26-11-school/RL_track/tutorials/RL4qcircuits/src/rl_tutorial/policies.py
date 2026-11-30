"""Stochastic policy for discrete actions: a neural network outputs logits."""

import jax
import jax.numpy as jnp

from .networks import mlp


def log_prob_of(logits, actions):
    """log pi(a|s) for the actions actually taken; works for any batch shape."""
    log_p = jax.nn.log_softmax(logits)
    return jnp.take_along_axis(log_p, actions[..., None], axis=-1)[..., 0]


def make_categorical_policy(params):
    """Return policy(key, obs) -> (action, log_prob) for the rollout."""

    def policy(key, obs):
        logits = mlp(params, obs)
        action = jax.random.categorical(key, logits)
        return action, log_prob_of(logits, action)

    return policy


# ----------------------------------------------------------------------------
# Action distributions. The actor network outputs `n_outputs(n_actions)` numbers
# per state; the distribution turns them into samples, log-probabilities and entropy.
# ----------------------------------------------------------------------------
from typing import Callable, NamedTuple  # noqa: E402


class Distribution(NamedTuple):
    n_outputs: Callable  # n_actions -> number of network outputs
    sample: Callable  # (key, out) -> action
    log_prob: Callable  # (out, action) -> log pi(a|s)
    entropy: Callable  # out -> entropy


CATEGORICAL = Distribution(
    n_outputs=lambda n: n,
    sample=lambda key, logits: jax.random.categorical(key, logits),
    log_prob=log_prob_of,
    entropy=lambda logits: -jnp.sum(jax.nn.softmax(logits) * jax.nn.log_softmax(logits), axis=-1),
)


def _gaussian_split(out):
    n = out.shape[-1] // 2
    mean, log_std = out[..., :n], jnp.clip(out[..., n:], -5.0, 2.0)
    return mean, log_std


def _gaussian_sample(key, out):
    mean, log_std = _gaussian_split(out)
    return mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)


def _gaussian_log_prob(out, action):
    mean, log_std = _gaussian_split(out)
    z = (action - mean) / jnp.exp(log_std)
    return jnp.sum(-0.5 * z**2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


def _gaussian_entropy(out):
    _, log_std = _gaussian_split(out)
    return jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e), axis=-1)


# diagonal Gaussian: the network outputs means and log standard deviations
GAUSSIAN = Distribution(
    n_outputs=lambda n: 2 * n,
    sample=_gaussian_sample,
    log_prob=_gaussian_log_prob,
    entropy=_gaussian_entropy,
)


def make_policy(params, dist: Distribution = CATEGORICAL):
    """policy(key, obs) -> (action, log_prob) for any action distribution."""

    def policy(key, obs):
        out = mlp(params, obs)
        action = dist.sample(key, out)
        return action, dist.log_prob(out, action)

    return policy
