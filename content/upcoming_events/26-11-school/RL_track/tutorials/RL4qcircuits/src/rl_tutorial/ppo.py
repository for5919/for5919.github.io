"""Minimal PPO (clipped surrogate) with a separate critic and GAE.

Uses the same episode-batch rollout as REINFORCE, so the two algorithms
see exactly the same data per iteration and can be compared fairly.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from .networks import init_mlp, mlp
from .policies import CATEGORICAL, GAUSSIAN, make_policy
from .rollout import rollout


class PPOConfig(NamedTuple):
    n_envs: int = 16  # episodes per iteration
    lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    n_epochs: int = 4  # passes over the same batch
    n_minibatches: int = 4
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    hidden: int = 64
    continuous: bool = False  # Gaussian policy for continuous actions


def compute_gae(rewards, values, mask, gamma, lam):
    """Generalised advantage estimation for one episode, all arrays (T,).

    delta_t = r_t + gamma V(s_{t+1}) - V(s_t),   A_t = delta_t + gamma lam A_{t+1}
    Bootstrapping stops where the episode ended (mask_{t+1} = 0).
    """
    next_mask = jnp.append(mask[1:], 0.0)
    next_values = jnp.append(values[1:], 0.0) * next_mask
    deltas = rewards + gamma * next_values - values

    def backward(A_next, x):
        delta, m_next = x
        A = delta + gamma * lam * m_next * A_next
        return A, A

    _, adv = jax.lax.scan(backward, jnp.array(0.0), (deltas, next_mask), reverse=True)
    adv = adv * mask
    return adv, adv + values  # advantages, value targets


def ppo_loss(params, batch, clip_eps, vf_coef, ent_coef, dist=CATEGORICAL):
    """batch = (obs, actions, old_log_probs, advantages, value_targets, mask)."""
    actor, critic = params
    obs, actions, old_log_p, adv, targets, mask = batch

    out = mlp(actor, obs)
    log_p = dist.log_prob(out, actions)
    ratio = jnp.exp(log_p - old_log_p)
    surrogate = jnp.minimum(ratio * adv,
                            jnp.clip(ratio, 1 - clip_eps, 1 + clip_eps) * adv)

    values = mlp(critic, obs)[..., 0]
    value_loss = (values - targets) ** 2

    entropy = dist.entropy(out)

    per_step = -surrogate + vf_coef * value_loss - ent_coef * entropy
    return jnp.sum(mask * per_step) / jnp.maximum(jnp.sum(mask), 1.0)


def get_dist(cfg: PPOConfig):
    return GAUSSIAN if cfg.continuous else CATEGORICAL


def init(key, obs_dim, n_actions, cfg: PPOConfig):
    k1, k2 = jax.random.split(key)
    n_out = get_dist(cfg).n_outputs(n_actions)
    actor = init_mlp(k1, [obs_dim, cfg.hidden, cfg.hidden, n_out], scale_last=0.01)
    critic = init_mlp(k2, [obs_dim, cfg.hidden, cfg.hidden, 1])
    params = (actor, critic)
    opt = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr))
    return params, opt, opt.init(params)


def make_train_step(env, env_params, cfg: PPOConfig, opt, dist=None):
    """dist: the action distribution (default: categorical, or Gaussian if cfg.continuous); pass your own to use it."""
    dist = dist or get_dist(cfg)

    def loss_fn(params, batch, clip_eps, vf_coef, ent_coef):
        return ppo_loss(params, batch, clip_eps, vf_coef, ent_coef, dist=dist)

    @jax.jit
    def train_step(params, opt_state, key):
        actor, critic = params
        key, k_roll = jax.random.split(key)
        traj = rollout(k_roll, make_policy(actor, dist), env.reset, env.step,
                       env_params, cfg.n_envs, env_params.max_steps)
        values = mlp(critic, traj.obs)[..., 0] * traj.mask
        adv, targets = jax.vmap(compute_gae, in_axes=(0, 0, 0, None, None))(
            traj.rewards, values, traj.mask, cfg.gamma, cfg.gae_lambda)
        n_valid = traj.mask.sum()
        mean = adv.sum() / n_valid
        std = jnp.sqrt(((adv - mean) ** 2 * traj.mask).sum() / n_valid)
        adv = (adv - mean) / (std + 1e-8) * traj.mask

        flat = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]),
                            (traj.obs, traj.actions, traj.log_probs, adv, targets, traj.mask))
        n = flat[0].shape[0]
        mb_size = n // cfg.n_minibatches

        def epoch(carry, key):
            params, opt_state = carry
            perm = jax.random.permutation(key, n)[: mb_size * cfg.n_minibatches]
            mbs = jax.tree.map(lambda x: x[perm].reshape(cfg.n_minibatches, mb_size, *x.shape[1:]), flat)

            def minibatch(carry, mb):
                params, opt_state = carry
                loss, grads = jax.value_and_grad(loss_fn)(
                    params, mb, cfg.clip_eps, cfg.vf_coef, cfg.ent_coef)
                updates, opt_state = opt.update(grads, opt_state, params)
                return (optax.apply_updates(params, updates), opt_state), loss

            return jax.lax.scan(minibatch, (params, opt_state), mbs)

        (params, opt_state), losses = jax.lax.scan(
            epoch, (params, opt_state), jax.random.split(key, cfg.n_epochs))
        metrics = {"episode_return": traj.rewards.sum(1).mean(),
                   "env_steps": n_valid, "loss": losses.mean()}
        return params, opt_state, metrics

    return train_step
