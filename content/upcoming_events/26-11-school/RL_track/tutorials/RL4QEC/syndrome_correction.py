"""Learn to correct X errors on a small code from noisy check readings, with PPO (envs/syndrome_env.py).

    python syndrome_correction.py

Trains NUM_AGENTS agents at once, then measures the logical error rate per round of every agent and of
two fixed decoders.  The rate table, training plots and both configs go to Results/syndrome_<code>_<n>/.
"""

import os

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from envs.syndrome_env import (SyndromeEnv, STEANE_Z_CHECKS, STEANE_Z_LOGICAL,
                               SURFACE9_Z_CHECKS, SURFACE9_Z_LOGICAL)
from training import train_agents, write_config
import PPO as algo

CODES = {"steane":   (STEANE_Z_CHECKS, STEANE_Z_LOGICAL),
         "surface9": (SURFACE9_Z_CHECKS, SURFACE9_Z_LOGICAL)}

ENV_CONFIG = {
    "p": 0.02,               # X error probability per data qubit per round
    "p_m": 0.02,             # probability that a check reading is wrong
    "window": 3,             # rounds of readings (and own flips) the agent sees
    "max_steps": 200,        # rounds per episode at most
}

# training = NUM_UPDATES = TOTAL_TIMESTEPS // (NUM_STEPS * NUM_ENVS) updates, one after another
#   └─ one update = NUM_STEPS rounds in each of NUM_ENVS envs, then UPDATE_EPOCHS passes over them
#        └─ one pass = NUM_MINIBATCHES Adam steps
PPO_CONFIG = {
    "SEED": 0,
    "NUM_AGENTS": 10,        # independent agents trained at once, one seed each
    "NUM_ENVS": 64,
    "NUM_STEPS": 128,
    "TOTAL_TIMESTEPS": 3_000_000,
    "LR": 1e-3,
    "ANNEAL_LR": True,
    "LR_DEC_FAC": 1.0,
    "UPDATE_EPOCHS": 4,
    "NUM_MINIBATCHES": 4,
    "GAMMA": 0.95,           # looks 1/(1-GAMMA) = 20 rounds ahead; see "Time scales" in envs/syndrome_env.py
    "GAE_LAMBDA": 0.95,
    "CLIP_EPS": 0.2,         # 0.6 already lets the policy collapse onto "wait"
    "ENT_COEF": 0.01,
    "VF_COEF": 0.5,
    "MAX_GRAD_NORM": 0.5,
    "ACTIVATION": "relu",
}


def wait_decoder(env):
    """Never flip."""
    return lambda obs: jnp.full(obs.shape[0], env.n)


def lookup_decoder(env):
    """Trust the newest reading: flip one qubit of the lightest correction for it (on Steane, the
    qubit the reading names), and wait if the reading is all 0."""
    def decoder(obs):
        s = (obs[:, :env.m] @ env.powers).astype(jnp.int32)   # obs starts with the newest reading
        correction = env.table[s]
        return jnp.where(correction.any(-1), jnp.argmax(correction, -1), env.n)
    return decoder


def agent_decoder(logits_fn, params):
    """Always the most likely action of a trained agent."""
    return lambda obs: jnp.argmax(logits_fn(params, obs), -1)


def logical_error_rate(env, decoder, key, n_envs=2048, rounds=2000):
    """
    Play `rounds` rounds in n_envs envs, choosing actions with decoder(obs).  A lost logical qubit
    starts a new episode, and no episode is cut at max_steps, so losses / rounds played is the
    logical error rate per round.  Returns (logical error rate per round, flips per round).
    The same key gives every decoder the same errors.
    """
    env = SyndromeEnv(env.z_checks, env.z_logical, env.p, env.p_m, env.window, max_steps=rounds + 1)
    obs, state = jax.vmap(lambda _: env.reset_env())(jnp.arange(n_envs))

    def one_round(carry, key):
        obs, state = carry
        action = decoder(obs)
        obs, state, reward, done, info = jax.vmap(env.step_env)(jax.random.split(key, n_envs), state, action)
        obs, state = jax.vmap(lambda d, o, s: jax.lax.cond(d, env.reset_env, lambda: (o, s)))(done, obs, state)
        return (obs, state), (reward < 0, action < env.n)

    _, (lost, flipped) = jax.lax.scan(one_round, (obs, state), jax.random.split(key, rounds))
    return lost.mean(), flipped.mean()


def plot_syndrome_training(metrics, folder):
    """One panel per quantity, one line per agent, against the update step; saved as folder/training.png.
    episode_return is not drawn: it is -1 for every lost episode, so it only repeats the success rate."""
    length = np.asarray(metrics["episode_length"])
    panels = [(length,                                                 "Rounds survived"),
              (np.asarray(metrics["success_rate"]),                    "Survived max_steps"),
              (np.asarray(metrics["episode_depth"]) / np.maximum(length, 1), "Flips per round")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (values, label) in zip(axes, panels):
        ax.plot(values.T, lw=0.8)
        ax.set_xlabel("Update step")
        ax.set_ylabel(label)
    fig.tight_layout()
    os.makedirs(folder, exist_ok=True)
    fig.savefig(f"{folder}/training.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    code = "steane"          # "steane" or "surface9"

    env  = SyndromeEnv(*CODES[code], **ENV_CONFIG)
    outs = train_agents(env, PPO_CONFIG, algo)   # every array has a leading NUM_AGENTS axis
    folder = f"Results/syndrome_{code}_{env.n}"
    plot_syndrome_training(outs["metrics"], folder)

    key = jax.random.PRNGKey(1)
    logits_fn = algo.make_policy(PPO_CONFIG, env)
    rates = {"always wait": logical_error_rate(env, wait_decoder(env), key),
             "lookup":      logical_error_rate(env, lookup_decoder(env), key)}
    agent_rates, agent_flips = jax.vmap(
        lambda params: logical_error_rate(env, agent_decoder(logits_fn, params), key))(outs["params"])
    for i in range(PPO_CONFIG["NUM_AGENTS"]):
        rates[f"agent {i}"] = (agent_rates[i], agent_flips[i])

    lines = [f"{'decoder':<12} {'errors/round':>12} {'rounds/error':>12} {'flips/round':>11}"]
    for name, (rate, flips) in rates.items():
        lines.append(f"{name:<12} {float(rate):12.4f} {1 / float(rate):12.1f} {float(flips):11.3f}")
    print("\n".join(lines))
    with open(f"{folder}/decoders.txt", "w") as f:
        f.write("\n".join(lines) + "\n")

    write_config(PPO_CONFIG, f"{folder}/training_config.txt")
    write_config({"code": code, "z_checks": env.z_checks, "z_logical": env.z_logical, **ENV_CONFIG},
                 f"{folder}/env_config.txt")
    print("Results saved in folder:", folder)
