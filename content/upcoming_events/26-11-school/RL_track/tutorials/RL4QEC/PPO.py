"""PPO (Proximal Policy Optimization), adapted from PureJaxRL (https://github.com/luchris429/purejaxrl).

PPO adds two things to reinforce.py:
  - a critic V(s): a second network that guesses the discounted reward still to come from state s,
        V(s_t) ≈ r_t + GAMMA r_{t+1} + GAMMA^2 r_{t+2} + ...      (r_t = reward at step t)
    It replaces the mean-over-episodes baseline of reinforce.py.
  - several gradient steps on the same data, kept safe by a clip (step 3).

One update:
    1. Play NUM_STEPS steps in each of NUM_ENVS parallel envs with the current policy, called π_old.
       For every step t store the observation s_t, action a_t, reward r_t, done_t (True if the
       episode ended at step t), log π_old(a_t|s_t) and V(s_t).  An env whose episode ended starts
       a new one (reset_env) and keeps playing, so one rollout can hold the end of one episode and
       the start of the next.
    2. Advantage A_t, "how much better than the critic expected did a_t turn out?", by GAE
       (generalised advantage estimation), computed backwards from the last stored step:
           δ_t = r_t + GAMMA V(s_{t+1}) (1 - done_t) - V(s_t)       surprise of one step
           A_t = δ_t + GAMMA GAE_LAMBDA (1 - done_t) A_{t+1}
       so A_t = δ_t + (GAMMA GAE_LAMBDA) δ_{t+1} + (GAMMA GAE_LAMBDA)^2 δ_{t+2} + ... up to the
       episode's end: (1 - done_t) = 0 at an episode's last step, so the next episode, which
       already sits at s_{t+1}, does not leak in.  Target for the critic: G_t = A_t + V(s_t).
    3. UPDATE_EPOCHS times: shuffle the NUM_STEPS * NUM_ENVS stored steps, cut them into
       NUM_MINIBATCHES minibatches and take one Adam step on each.  π is the policy being trained;
       π_old stays the policy of step 1 all along.
           ratio_t = π(a_t|s_t) / π_old(a_t|s_t)
           actor   = -mean( min( ratio_t A_t,  clip(ratio_t, 1 - CLIP_EPS, 1 + CLIP_EPS) A_t ) )
           critic  = mean( (V(s_t) - G_t)^2 )
           loss    = actor + VF_COEF critic - ENT_COEF mean(entropy of π)
       A_t is rescaled to mean 0 and std 1 in each minibatch.
       The clip: once π(a_t|s_t) has grown above (1 + CLIP_EPS) π_old(a_t|s_t) for A_t > 0, or has
       shrunk below (1 - CLIP_EPS) π_old(a_t|s_t) for A_t < 0, step t gives no more gradient.  A step
       that moved against A_t is never clipped, so it still gets corrected.
       At the first Adam step ratio_t = 1, and the actor gradient is reinforce.py's, -mean(A_t ∇ log π(a_t|s_t)).

NUM_UPDATES = TOTAL_TIMESTEPS // (NUM_STEPS * NUM_ENVS)
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

ACTIVATIONS = {"relu": nn.relu, "tanh": nn.tanh, "elu": nn.elu, "gelu": nn.gelu}


class ActorCritic(nn.Module):
    """
    observation s -> (log π(a|s) for every action a,  V(s)).
    Actor and critic are two separate networks with two hidden layers of 128; they share only the input.
    """
    action_dim: int
    activation: str = "relu"

    @nn.compact
    def __call__(self, obs):
        act = ACTIVATIONS[self.activation]

        def network(out_dim, out_scale):
            # Orthogonal random weights (PureJaxRL's choice), scale √2 in the hidden layers. Biases start at 0.
            x = act(nn.Dense(128, kernel_init=nn.initializers.orthogonal(2 ** 0.5))(obs))
            x = act(nn.Dense(128, kernel_init=nn.initializers.orthogonal(2 ** 0.5))(x))
            return nn.Dense(out_dim, kernel_init=nn.initializers.orthogonal(out_scale))(x)

        logits = network(self.action_dim, 0.01)   # actor; small last layer: the first policy is almost uniform
        value  = network(1, 1.0)[..., 0]          # critic; one number per observation
        # Logits z_a -> log π(a|s) = z_a - log Σ_b exp(z_b)
        return jax.nn.log_softmax(logits), value


def make_policy(config, env):
    """logits(params, obs), used to run the trained agent.  Returns log π(a|s), which are logits too."""
    network = ActorCritic(env.action_dim(), config["ACTIVATION"])
    return lambda params, obs: network.apply(params, obs)[0]


def make_train(config, env):
    """
    config: NUM_ENVS, NUM_STEPS, TOTAL_TIMESTEPS, LR, ANNEAL_LR, LR_DEC_FAC, UPDATE_EPOCHS, NUM_MINIBATCHES,
            GAMMA, GAE_LAMBDA, CLIP_EPS, ENT_COEF, VF_COEF, MAX_GRAD_NORM, ACTIVATION.
    make_train also writes NUM_UPDATES and MINIBATCH_SIZE into config, so training.py saves them with the run.
    Returns train(key) -> {"params": network parameters,
                           "metrics": per-update mean episode_return, episode_length, success_rate, episode_depth}
    """
    n_envs, n_steps, n_minibatches = config["NUM_ENVS"], config["NUM_STEPS"], config["NUM_MINIBATCHES"]
    batch_size  = n_steps * n_envs                        # steps stored per rollout
    num_updates = config["TOTAL_TIMESTEPS"] // n_steps // n_envs
    config["NUM_UPDATES"]    = num_updates
    config["MINIBATCH_SIZE"] = batch_size // n_minibatches

    network = ActorCritic(env.action_dim(), config["ACTIVATION"])

    def learning_rate(count):
        """Used if ANNEAL_LR: falls linearly from LR to LR * (1 - LR_DEC_FAC) over the run.
        count = number of Adam steps so far."""
        updates_done = count // (n_minibatches * config["UPDATE_EPOCHS"])
        return config["LR"] * (1.0 - config.get("LR_DEC_FAC", 1.0) * updates_done / num_updates)

    # Adam, after scaling any gradient whose norm is above MAX_GRAD_NORM down to that norm.
    optimizer = optax.chain(
        optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
        optax.adam(learning_rate if config["ANNEAL_LR"] else config["LR"], eps=1e-5),
    )

    reset = jax.vmap(lambda _: env.reset_env())   # the input only tells vmap how many envs
    step  = jax.vmap(env.step_env)

    def reset_where_done(done, obs, state):
        """The env does not reset itself: start a new episode (reset_env) in every env with done = True."""
        return jax.vmap(lambda d, o, s: jax.lax.cond(d, env.reset_env, lambda: (o, s)))(done, obs, state)

    def rollout(params, obs, state, key):
        """Step 1.  Every array in traj has shape (NUM_STEPS, NUM_ENVS, ...)."""
        def one_step(carry, _):
            obs, state, key = carry
            log_probs, value = network.apply(params, obs)              # log π_old(.|s), V(s)
            key, action_key = jax.random.split(key)
            action   = jax.random.categorical(action_key, log_probs)   # a ~ π_old(.|s)
            log_prob = (log_probs * jax.nn.one_hot(action, env.action_dim())).sum(-1)   # log π_old(a|s)
            key, step_key = jax.random.split(key)
            next_obs, state, reward, done, info = step(jax.random.split(step_key, n_envs), state, action)
            data = {"obs": obs, "action": action, "log_prob": log_prob, "value": value,
                    "reward": reward, "done": done, "info": info}
            next_obs, state = reset_where_done(done, next_obs, state)
            return (next_obs, state, key), data

        (obs, state, key), traj = jax.lax.scan(one_step, (obs, state, key), None, n_steps)
        return traj, obs, state, key

    def gae(traj, last_value):
        """Step 2.  Advantages A_t and critic targets G_t, both of shape (NUM_STEPS, NUM_ENVS).
        last_value = V of the observation after the rollout; it stands in for the rewards not played yet."""
        def one_step_back(carry, t):
            next_advantage, next_value = carry                # A_{t+1}, V(s_{t+1})
            reward, value, done = t
            delta     = reward + config["GAMMA"] * next_value * (1 - done) - value
            advantage = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * next_advantage
            return (advantage, value), advantage

        start = (jnp.zeros_like(last_value), last_value)
        _, advantages = jax.lax.scan(one_step_back, start, (traj["reward"], traj["value"], traj["done"]),
                                     reverse=True)
        return advantages, advantages + traj["value"]

    def loss_fn(params, mb):
        """Step 3: the PPO loss on one minibatch mb."""
        log_probs, value = network.apply(params, mb["obs"])        # π and V with the current params
        log_prob = (log_probs * jax.nn.one_hot(mb["action"], env.action_dim())).sum(-1)   # log π(a_t|s_t)

        adv     = (mb["advantage"] - mb["advantage"].mean()) / (mb["advantage"].std() + 1e-8)
        ratio   = jnp.exp(log_prob - mb["log_prob"])               # π(a_t|s_t) / π_old(a_t|s_t)
        clipped = jnp.clip(ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"])
        actor_loss = jnp.mean(-jnp.minimum(ratio * adv, clipped * adv))

        value_loss = jnp.mean(jnp.square(value - mb["target"]))
        entropy    = jnp.mean(-(log_probs * jnp.exp(log_probs)).sum(-1))   # S(s) = -Σ_a π(a|s) log π(a|s)
        return actor_loss + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy

    def adam_step(carry, mb):
        params, opt_state = carry
        grads = jax.grad(loss_fn)(params, mb)
        updates, opt_state = optimizer.update(grads, opt_state)
        return (optax.apply_updates(params, updates), opt_state), None

    def shuffle_into_minibatches(batch, key):
        """(NUM_STEPS, NUM_ENVS, ...) -> (NUM_MINIBATCHES, MINIBATCH_SIZE, ...), steps in random order."""
        order = jax.random.permutation(key, batch_size)
        def cut(x):
            x = x.reshape((batch_size,) + x.shape[2:])            # one list of all stored steps
            return x[order].reshape((n_minibatches, -1) + x.shape[1:])
        return jax.tree_util.tree_map(cut, batch)

    def update(carry, _):
        params, opt_state, obs, state, key = carry

        traj, obs, state, key = rollout(params, obs, state, key)              # step 1
        _, last_value = network.apply(params, obs)
        advantages, targets = gae(traj, last_value)                           # step 2
        batch = {"obs": traj["obs"], "action": traj["action"], "log_prob": traj["log_prob"],
                 "advantage": advantages, "target": targets}

        def one_epoch(carry, _):                                              # step 3
            params, opt_state, key = carry
            key, shuffle_key = jax.random.split(key)
            minibatches = shuffle_into_minibatches(batch, shuffle_key)
            (params, opt_state), _ = jax.lax.scan(adam_step, (params, opt_state), minibatches)
            return (params, opt_state, key), None

        (params, opt_state, key), _ = jax.lax.scan(one_epoch, (params, opt_state, key), None,
                                                   config["UPDATE_EPOCHS"])

        # Means over the episodes that ended during this rollout (info is 0 at every other step).
        info = traj["info"]
        n_ended = jnp.maximum((info["episode_length"] > 0).sum(), 1)
        metrics = {
            "episode_return": info["episode_return"].sum() / n_ended,
            "episode_length": info["episode_length"].sum() / n_ended,
            "success_rate":   info["success"].sum() / n_ended,
            "episode_depth":  info["depth"].sum() / n_ended,
        }
        return (params, opt_state, obs, state, key), metrics

    def train(key):
        key, init_key = jax.random.split(key)
        params = network.init(init_key, jnp.zeros(env.observation_dim()))
        obs, state = reset(jnp.arange(n_envs))
        carry = (params, optimizer.init(params), obs, state, key)
        carry, metrics = jax.lax.scan(update, carry, None, num_updates)
        return {"params": carry[0], "metrics": metrics}

    return train
