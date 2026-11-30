"""Collect a batch of full episodes from any environment with the common interface.

Every episode is unrolled for exactly ``max_steps`` steps (needed for
``jax.lax.scan``). After an episode terminates, the remaining steps are
padding: ``mask`` is 0 there and they must be ignored by the learning rule.
"""

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp


class Trajectory(NamedTuple):
    obs: jax.Array  # (n_envs, T, obs_dim)
    actions: jax.Array  # (n_envs, T)
    log_probs: jax.Array  # (n_envs, T)   log pi(a_t|s_t) at collection time
    rewards: jax.Array  # (n_envs, T)
    mask: jax.Array  # (n_envs, T)   1 while the episode is running, 0 after


def rollout(key, policy: Callable, env_reset: Callable, env_step: Callable,
            env_params, n_envs: int, max_steps: int) -> Trajectory:
    """policy(key, obs) -> (action, log_prob) for a single observation."""

    def single_episode(key):
        key, k_reset = jax.random.split(key)
        obs, state = env_reset(k_reset, env_params)

        def body(carry, _):
            key, obs, state, alive = carry
            key, k_act, k_env = jax.random.split(key, 3)
            action, log_prob = policy(k_act, obs)
            next_obs, next_state, reward, done = env_step(k_env, state, action, env_params)
            out = (obs, action, log_prob, reward * alive, alive)
            alive = alive * (1.0 - done.astype(jnp.float32))
            return (key, next_obs, next_state, alive), out

        _, (o, a, lp, r, m) = jax.lax.scan(
            body, (key, obs, state, jnp.array(1.0)), None, length=max_steps)
        return Trajectory(o, a, lp, r, m)

    return jax.vmap(single_episode)(jax.random.split(key, n_envs))
