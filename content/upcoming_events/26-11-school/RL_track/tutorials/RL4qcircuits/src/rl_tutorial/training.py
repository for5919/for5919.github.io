"""Generic training loop and evaluation helpers shared by all algorithms."""

import time

import jax
import numpy as np

from .policies import make_categorical_policy
from .rollout import rollout


def train(algo, env, env_params, cfg, n_iters, obs_dim, n_actions, seed=0, log_every=50,
          **step_kwargs):
    """algo: a module with init(key, obs_dim, n_actions, cfg) and make_train_step(...).

    Extra keyword arguments are passed to algo.make_train_step (e.g. dist=your own action distribution).
    Returns the trained parameters and a history dict of numpy arrays.
    """
    key = jax.random.key(seed)
    key, k_init = jax.random.split(key)
    params, opt, opt_state = algo.init(k_init, obs_dim, n_actions, cfg)
    train_step = algo.make_train_step(env, env_params, cfg, opt, **step_kwargs)

    history = {"episode_return": [], "env_steps": []}
    t0 = time.time()
    for it in range(n_iters):
        key, k = jax.random.split(key)
        params, opt_state, metrics = train_step(params, opt_state, k)
        history["episode_return"].append(float(metrics["episode_return"]))
        history["env_steps"].append(float(metrics["env_steps"]))
        if log_every and (it % log_every == 0 or it == n_iters - 1):
            print(f"iter {it:5d} | avg return {history['episode_return'][-1]:7.1f} "
                  f"| {time.time() - t0:5.1f} s")
    history = {k: np.array(v) for k, v in history.items()}
    history["env_steps"] = np.cumsum(history["env_steps"])
    return params, history


def actor_params(params):
    """PPO stores (actor, critic); REINFORCE stores only the actor."""
    return params[0] if isinstance(params, tuple) else params


def record_episode(key, params, env, env_params, dist=None):
    """Run one episode with the (stochastic) policy; returns the observations until it ends."""
    from .policies import CATEGORICAL, make_policy
    policy = make_policy(actor_params(params), dist or CATEGORICAL)
    traj = rollout(key, policy, env.reset, env.step, env_params, 1, env_params.max_steps)
    n = int(traj.mask[0].sum())
    return np.asarray(traj.obs[0, :n]), np.asarray(traj.actions[0, :n])


def collect_states(key, policy, env, env_params, n_envs):
    """Play n_envs episodes of fixed length env_params.max_steps and keep the environment states.

    policy(key, obs) -> (action, anything). Returns (initial_states, states, actions), where
    `states` are the states after every step, stacked as (n_envs, max_steps, ...).
    Meant for environments whose episodes always last max_steps steps (e.g. the qubit).
    """

    def episode(key):
        key, k_reset = jax.random.split(key)
        obs, state = env.reset(k_reset, env_params)
        initial_state = state

        def body(carry, _):
            key, obs, state = carry
            key, k_act, k_env = jax.random.split(key, 3)
            action, _ = policy(k_act, obs)
            obs, state, _, _ = env.step(k_env, state, action, env_params)
            return (key, obs, state), (state, action)

        _, (states, actions) = jax.lax.scan(body, (key, obs, state), None, length=env_params.max_steps)
        return initial_state, states, actions

    return jax.jit(jax.vmap(episode))(jax.random.split(key, n_envs))


def greedy_policy(actor, continuous=False):
    """The most likely action (argmax of the logits, or the mean of the Gaussian)."""
    from .networks import mlp

    def policy(key, obs):
        out = mlp(actor, obs)
        action = out[..., : out.shape[-1] // 2] if continuous else jax.numpy.argmax(out, axis=-1)
        return action, 0.0

    return policy
