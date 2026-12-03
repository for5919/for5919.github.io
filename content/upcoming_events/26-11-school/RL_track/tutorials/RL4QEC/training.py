"""Train agents, run the trained policies, and save circuits, plots and configs."""

import os
import time

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from circuit_utilities import decode_actions, draw_circuit


def train_agents(env, config, algo):
    """
    Train config["NUM_AGENTS"] independent agents at once (vmap), each from its own seed.
    algo: a module with make_train(config, env), i.e. reinforce or PPO.
    Returns {"params": ..., "metrics": ...}, every array with a leading NUM_AGENTS axis.
    """
    keys  = jax.random.split(jax.random.PRNGKey(config["SEED"]), config["NUM_AGENTS"])
    train = jax.jit(jax.vmap(algo.make_train(config, env)))

    t0 = time.perf_counter()
    # JAX returns before the computation ends; block, or the time is only compile + dispatch.
    outs = jax.block_until_ready(train(keys))
    print(f"Training finished in {time.perf_counter() - t0:.1f} s")
    return outs


def greedy_episodes(env, params, logits_fn):
    """
    Play one episode per agent, always choosing the most likely gate.
    Returns [(actions, success), ...], one entry per agent.
    """
    step     = jax.jit(env.step_env)
    logits   = jax.jit(logits_fn)
    # vmap in train_agents over n_agents adds a leading n_agents axis
    n_agents = jax.tree_util.tree_leaves(params)[0].shape[0]

    episodes = []
    for i in range(n_agents):
        agent_params = jax.tree_util.tree_map(lambda p: p[i], params)
        obs, state = env.reset_env()
        actions = []
        for _ in range(env.max_steps):
            action = int(jnp.argmax(logits(agent_params, obs)))
            obs, state, reward, done, info = step(None, state, action)
            actions.append(action)
            if done:
                break
        episodes.append((actions, bool(info["success"])))
    return episodes


def run_policy(env, params, logits_fn, folder=None):
    """
    Returns {agent index: actions} for every agent whose greedy episode prepares the target,
    and saves those circuits into folder (folder=None: nothing saved): circuit_<i>.png, a
    drawing, and circuit_<i>.txt, the gate list, which can be pasted as ENCODER into
    logical_state_flag_preparation.py.
    """
    episodes = greedy_episodes(env, params, logits_fn)
    circuits = {i: actions for i, (actions, success) in enumerate(episodes) if success}
    print(f"{len(circuits)} of {len(episodes)} agents prepare the target.")
    if circuits and folder is not None:
        os.makedirs(folder, exist_ok=True)
        before = list(getattr(env, "encoder", ()))             # FlagEnv: its encoder comes first
        for i, actions in circuits.items():
            draw_circuit(env, actions, filename=f"{folder}/circuit_{i}.png", before=before)
            with open(f"{folder}/circuit_{i}.txt", "w") as f:
                f.write(repr(before + decode_actions(env, actions)) + "\n")
        print("Circuits saved in folder:", folder)
    return circuits


def plot_training(metrics, folder=None):
    """
    One panel per metric, one line per agent, against the update step.
    Saved as folder/training.png, or shown (folder=None, e.g. in a notebook).
    """
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    # axes is a 2x2 array; .flat walks it panel by panel (zip(axes, ...) would give the rows)
    for ax, (key, label) in zip(axes.flat, [("episode_return", "Return"),
                                       ("episode_length", "Circuit size"),
                                       ("success_rate",   "Success rate"),
                                       ("episode_depth",  "Depth")]):
        ax.plot(np.asarray(metrics[key]).T, lw=0.8)
        ax.set_xlabel("Update step")
        ax.set_ylabel(label)
    fig.tight_layout()
    if folder is None:
        plt.show()
    else:
        os.makedirs(folder, exist_ok=True)
        fig.savefig(f"{folder}/training.png", bbox_inches="tight")
        plt.close(fig)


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
                  "shaping":     env.shaping.__name__,
                  "similarity":  env.similarity.__name__,
                  "cost":        env.cost,
                  "edge_cost":   env.edge_cost,
                  "gate_cost":   env.gate_cost,
                  "success_bonus": env.success_bonus,
                  "extra_reward": env.extra_reward.__name__ if env.extra_reward else None},
                 f"{folder}/env_config.txt")


def save_flag_run(env, config, folder):
    """Write the training config and the FlagEnv settings next to the results."""
    os.makedirs(folder, exist_ok=True)
    write_config(config, f"{folder}/training_config.txt")
    write_config({"encoder":       env.encoder,
                  "n_anc":         env.n_anc,
                  "graph":         env.graph,
                  "max_steps":     env.max_steps,
                  "score":         env.score.__name__,
                  "shaping":       env.shaping.__name__,
                  "success_bonus": env.success_bonus,
                  "gate_cost":     env.gate_cost,
                  "S0":            env.S0},
                 f"{folder}/env_config.txt")
