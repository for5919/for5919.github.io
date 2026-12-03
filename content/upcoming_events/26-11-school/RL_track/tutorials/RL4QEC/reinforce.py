"""REINFORCE with a baseline: the simplest policy-gradient algorithm.

One update:
    1. Play NUM_ENVS episodes in parallel from |0>^n, sampling each gate from the policy.
    2. Return-to-go of every step:   G_t = r_t + GAMMA r_{t+1} + GAMMA^2 r_{t+2} + ...
    3. Advantage:                    A_t = G_t - (mean of G_t over the episodes still running at step t)
       "Did this episode do better than the others from step t on?"
    4. One gradient step on          loss = -mean( log pi(a_t | s_t) * A_t ) - ENT_COEF * mean(entropy)
       which makes actions with A_t > 0 more likely and those with A_t < 0 less likely.

Every episode runs for MAX_STEPS steps; steps after it ended are masked out, so both means
in 4. are over the (step, episode) pairs before that episode ended.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax


class Policy(nn.Module):
    """
    observation -> one logit per action z_a(s) per gate a in state s.
    π(a|s) = exp(z_a) / Σ_b exp(z_b),  so  log π(a|s) = z_a − log Σ_b exp(z_b).
    """
    action_dim: int
    hidden: int = 128

    @nn.compact
    def __call__(self, obs):
        # Flax default init: random weights with std 1/sqrt(number of inputs) (lecun_normal), zero bias.
        x = nn.relu(nn.Dense(self.hidden)(obs))
        x = nn.relu(nn.Dense(self.hidden)(x))
        # Zero init: the first policy is uniform over all gates.
        return nn.Dense(self.action_dim, kernel_init=nn.initializers.zeros)(x)


def make_policy(config, env):
    """logits(params, obs), used to run the trained agent."""
    return Policy(env.action_dim()).apply


def make_train(config, env):
    """
    config: NUM_ENVS, NUM_UPDATES, LR, GAMMA, ENT_COEF
    Returns train(key) -> {"params": policy parameters,
                           "metrics": per-update mean episode_return, episode_length,
                                      success_rate, episode_depth, entropy}
    """
    policy    = Policy(env.action_dim())
    optimizer = optax.adam(config["LR"])
    reset     = jax.vmap(lambda _: env.reset_env())
    step      = jax.vmap(lambda state, action: env.step_env(None, state, action))

    def rollout(params, key):
        """
        Play NUM_ENVS episodes.  Every array returned has shape (MAX_STEPS, NUM_ENVS, ...).
        At each step it samples a gate from the policy's probabilities (jax.random.categorical) 
        and applies it in all NUM_ENVS envs.
        A rollout lasts until done = success | step_count >= max_steps.
        JAX needs fixed array sizes, so the lax.scan always runs all MAX_STEPS steps for each 
        environment. An episode that succeeds early flips the alive flag to False, and from then 
        on its steps are masked
        """
        # reset_env takes no input; the arange only tells vmap how many copies of |0>^n to make.
        obs, state = reset(jnp.arange(config["NUM_ENVS"]))
        alive = jnp.ones(config["NUM_ENVS"], dtype=bool)   # False once an episode has ended

        def one_step(carry, key):
            obs, state, alive = carry
            action = jax.random.categorical(key, policy.apply(params, obs)) # softmax(logits) -> π(a|s)
            next_obs, state, reward, done, info = step(state, action)
            data = {"obs": obs, "action": action, "alive": alive,
                    "reward": reward * alive, "success": info["success"] & alive, 
                    "depth": info["depth"] * alive}   # info["depth"] is 0 except at the episode end
            return (next_obs, state, alive & ~done), data

        keys = jax.random.split(key, env.max_steps)
        _, traj = jax.lax.scan(one_step, (obs, state, alive), keys)
        return traj

    def loss_fn(params, traj):
        # Return-to-go, accumulated backwards in time: G_t = r_t + GAMMA * G_{t+1}
        def discount(G_next, reward):
            G = reward + config["GAMMA"] * G_next
            return G, G
        _, G = jax.lax.scan(discount, jnp.zeros(config["NUM_ENVS"]), traj["reward"], reverse=True)

        # Baseline: the mean return-to-go at the same step, over the episodes still running.
        alive     = traj["alive"]
        baseline  = (G * alive).sum(1, keepdims=True) / jnp.maximum(alive.sum(1, keepdims=True), 1)
        advantage = G - baseline
        advantage = advantage / (advantage.std() + 1e-8)   # so LR need not depend on the reward scale

        # traj["obs"] ~ (MAX_STEPS, NUM_ENVS, observation_dim), policy.apply gives logits of same shape.
        log_probs_traj = jax.nn.log_softmax(policy.apply(params, traj["obs"]))       # all actions
        # traj["action"] ~ (MAX_STEPS, NUM_ENVS)
        log_prob_traj = (log_probs_traj * jax.nn.one_hot(traj["action"], env.action_dim())).sum(-1) # action actually taken
        entropy   = -(jnp.exp(log_probs_traj) * log_probs_traj).sum(-1) # S(s) = −Σ_a π(a|s) log π(a|s),

        n_steps      = alive.sum()
        pg_loss      = -(log_prob_traj * advantage * alive).sum() / n_steps
        mean_entropy = (entropy * alive).sum() / n_steps
        return pg_loss - config["ENT_COEF"] * mean_entropy, mean_entropy

    def update(carry, key):
        params, opt_state = carry
        traj  = rollout(params, key)
        grads, entropy = jax.grad(loss_fn, has_aux=True)(params, traj)
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        metrics = {
            "episode_return": traj["reward"].sum(0).mean(), # sum(0) over all steps. mean() over NUM_ENVS
            "episode_length": traj["alive"].sum(0).mean(),
            "success_rate":   traj["success"].any(0).mean(),
            "episode_depth":  traj["depth"].sum(0).mean(),   # the depth of the final circuit
            "entropy":        entropy,   # mean policy entropy over the steps played
        }
        return (params, opt_state), metrics

    def train(key):
        key, init_key = jax.random.split(key)
        params = policy.init(init_key, jnp.zeros(env.observation_dim()))
        keys   = jax.random.split(key, config["NUM_UPDATES"])
        (params, _), metrics = jax.lax.scan(update, (params, optimizer.init(params)), keys)
        return {"params": params, "metrics": metrics}

    return train
