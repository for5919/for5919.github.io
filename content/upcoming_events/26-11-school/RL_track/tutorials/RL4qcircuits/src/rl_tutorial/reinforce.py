"""REINFORCE (Monte-Carlo policy gradient) with reward-to-go and a baseline.

    grad J ~ 1/N sum_j sum_t grad log pi(a_t|s_t) (G_t - b),
    G_t = sum_{t' >= t} gamma^(t'-t) r_{t'}        (reward-to-go)
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from .networks import init_mlp, mlp
from .policies import log_prob_of, make_categorical_policy
from .rollout import rollout


class ReinforceConfig(NamedTuple):
    n_envs: int = 16  # episodes per policy update
    lr: float = 1e-3
    gamma: float = 0.99
    hidden: int = 64
    use_baseline: bool = True
    n_epochs: int = 1  # gradient steps on the same batch (1 = standard REINFORCE)


def reward_to_go(rewards, gamma):
    """rewards: (T,) -> G: (T,) with G_t = r_t + gamma * G_{t+1}."""

    def backward(G_next, r):
        G = r + gamma * G_next
        return G, G

    _, G = jax.lax.scan(backward, jnp.array(0.0), rewards, reverse=True)
    return G


def reinforce_loss(params, obs, actions, returns, mask, baseline):
    """Pseudo-loss whose gradient is minus the policy gradient."""
    log_p = log_prob_of(mlp(params, obs), actions)
    weights = jax.lax.stop_gradient(returns - baseline)
    return -jnp.sum(mask * log_p * weights) / jnp.sum(mask)


def init(key, obs_dim, n_actions, cfg: ReinforceConfig):
    params = init_mlp(
        key, [obs_dim, cfg.hidden, cfg.hidden, n_actions], scale_last=0.01
    )
    opt = optax.adam(cfg.lr)
    return params, opt, opt.init(params)


def make_train_step(env, env_params, cfg: ReinforceConfig, opt):
    """env is a module/namespace with reset and step."""

    @jax.jit
    def train_step(params, opt_state, key):
        traj = rollout(
            key,
            make_categorical_policy(params),
            env.reset,
            env.step,
            env_params,
            cfg.n_envs,
            env_params.max_steps,
        )
        returns = jax.vmap(reward_to_go, in_axes=(0, None))(traj.rewards, cfg.gamma)
        if cfg.use_baseline == "mean":
            b = jnp.sum(returns * traj.mask) / jnp.sum(traj.mask)
        else:
            b = 0.0
        for _ in range(cfg.n_epochs):
            loss, grads = jax.value_and_grad(reinforce_loss)(
                params, traj.obs, traj.actions, returns, traj.mask, b
            )
            updates, opt_state = opt.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
        metrics = {
            "episode_return": traj.rewards.sum(1).mean(),
            "env_steps": traj.mask.sum(),
            "loss": loss,
        }
        return params, opt_state, metrics

    return train_step
