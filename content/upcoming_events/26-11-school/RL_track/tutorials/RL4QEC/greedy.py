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
import os

import jax
import jax.numpy as jnp


def greedy_search(env, config):
    """
    config: NUM_STEPS
    """
    # reset_env takes no input; the arange only tells vmap how many copies of |0>^n to make.
    obs, state = env.reset_env()
    all_actions = jnp.arange(env.action_dim()) # env already lists all actions
    try_all_actions = jax.vmap(env.step_env, in_axes=(None, None, 0)) # 0 for action, one action per call
            
    def one_step(carry, _):
        state, done = carry
        _, next_states, _, _, info = try_all_actions(None, state, all_actions)
        action_greedy = jnp.argmax(next_states.prev_sim) # after step, prev_sim is the sim after gate.
        greedy_state = jax.tree_util.tree_map(lambda x: x[action_greedy], next_states)

        state = jax.tree_util.tree_map(lambda old_state, new_state: jnp.where(done, old_state, new_state), 
                                       state, greedy_state)
        data = {"action": action_greedy, "success": info["success"][action_greedy], "sim": greedy_state.prev_sim}
        return (state, done | info["success"][action_greedy]), data

    _, traj = jax.lax.scan(one_step, (state, False), length=config["NUM_STEPS"])
    return traj


def write_config(settings, path):
    """Write a dict as aligned "key : value" lines."""
    width = max(len(k) for k in settings)
    with open(path, "w") as f:
        for k, v in settings.items():
            f.write(f"{k:<{width}} : {v}\n")


def save_run(env, config, folder):
    """Write the training config and the CliffordEnv settings next to the results."""
    os.makedirs(folder, exist_ok=True)
    write_config(config, f"{folder}/training_config.txt")
    write_config({"target":      env.target_strings,
                  "graph":       env.graph,
                  "max_steps":   env.max_steps,
                  "similarity":  env.similarity.__name__},
                 f"{folder}/env_config.txt")