"""Find a circuit that prepares a target stabilizer state, with reinforcement learning.

    python logical_state_preparation.py

Trains NUM_AGENTS agents at once, then draws the circuit of every agent that prepares the
target exactly.  Circuits, training plots and both configs go to Results/<target_string>_<n>/,
where target_string ends in _a2a (all-to-all) or _nn (nearest-neighbour chain).
"""

from envs.Clifford_env import CliffordEnv, jaccard_similarity, max_reward, difference_reward
from training import train_agents, run_policy, plot_training, save_run


def all_to_all(n):
    """CX edges (control, target) between every pair of qubits, both directions."""
    return [(i, j) for i in range(n) for j in range(n) if i != j]


def nearest_neighbour(n):
    """CX edges along the chain 0-1-...-(n-1), both directions: offering both helps convergence a lot."""
    return [e for i in range(n - 1) for e in ((i, i + 1), (i + 1, i))]


def ghz_target(n):
    """GHZ state (|0...0> + |1...1>)/sqrt(2): generators +XX...X and +Z_i Z_{i+1}."""
    target = ["+" + "X" * n]
    for i in range(n - 1):
        s = ["I"] * n
        s[i] = s[i + 1] = "Z"
        target.append("+" + "".join(s))
    return target

# Logical |0> of the 7-qubit Steane code
STEANE_ZERO = ["+ZZZZZZZ", "+ZIZIZIZ", "+XIXIXIX", "+IZZIIZZ", "+IXXIIXX", "+IIIZZZZ", "+IIIXXXX"]

# Logical |0> of the distance-3 rotated surface code, qubits on a 3x3 grid (q = 3*row + col):
# X checks {0,1,3,4} {4,5,7,8} {1,2} {6,7}, Z checks {1,2,4,5} {3,4,6,7} {0,3} {5,8}, Z_L = Z0 Z1 Z2
SURFACE9_ZERO = ["+XXIXXIIII", "+IIIIXXIXX", "+IXXIIIIII", "+IIIIIIXXI",
                 "+IZZIZZIII", "+IIIZZIZZI", "+ZIIZIIIII", "+IIIIIZIIZ", "+ZZZIIIIII"]

# Logical |0> of the distance-5 rotated surface code, 5x5 grid (q = 5*row + col), same layout as above:
# square (r,c),(r,c+1),(r+1,c),(r+1,c+1) is an X check if r+c is even, a Z check if odd; X pairs on the
# top and bottom rows, Z pairs on the left and right columns; Z_L = Z0 Z1 Z2 Z3 Z4
SURFACE25_ZERO = [
    "+XXIIIXXIIIIIIIIIIIIIIIIII", "+IIXXIIIXXIIIIIIIIIIIIIIII", "+IIIIIIXXIIIXXIIIIIIIIIIII", "+IIIIIIIIXXIIIXXIIIIIIIIII",
    "+IIIIIIIIIIXXIIIXXIIIIIIII", "+IIIIIIIIIIIIXXIIIXXIIIIII", "+IIIIIIIIIIIIIIIIXXIIIXXII", "+IIIIIIIIIIIIIIIIIIXXIIIXX",
    "+IXXIIIIIIIIIIIIIIIIIIIIII", "+IIIXXIIIIIIIIIIIIIIIIIIII", "+IIIIIIIIIIIIIIIIIIIIXXIII", "+IIIIIIIIIIIIIIIIIIIIIIXXI",
    "+IZZIIIZZIIIIIIIIIIIIIIIII", "+IIIZZIIIZZIIIIIIIIIIIIIII", "+IIIIIZZIIIZZIIIIIIIIIIIII", "+IIIIIIIZZIIIZZIIIIIIIIIII",
    "+IIIIIIIIIIIZZIIIZZIIIIIII", "+IIIIIIIIIIIIIZZIIIZZIIIII", "+IIIIIIIIIIIIIIIZZIIIZZIII", "+IIIIIIIIIIIIIIIIIZZIIIZZI",
    "+ZIIIIZIIIIIIIIIIIIIIIIIII", "+IIIIIIIIIIZIIIIZIIIIIIIII", "+IIIIIIIIIZIIIIZIIIIIIIIII", "+IIIIIIIIIIIIIIIIIIIZIIIIZ",
    "+ZZZZZIIIIIIIIIIIIIIIIIIII"]


# training = NUM_UPDATES updates, one after another
#   └─ one update = NUM_ENVS episodes played in parallel, then one Adam step
#        └─ one episode = up to MAX_STEPS gates, starting from |0…0⟩
REINFORCE_CONFIG = {
    "SEED": 76,
    "NUM_AGENTS": 10,        # independent agents trained at once, one seed each
    "MAX_STEPS": 120,         # gates per episode
    "MAX_REWARD": True,      # reward shaping: max_reward, or difference_reward if False
    "NUM_ENVS": 64,          # episodes per update
    "NUM_UPDATES": 2000,
    "LR": 1e-3,
    "GAMMA": 0.99,
    "ENT_COEF": 0.02,
}

# For NUM_ENVS vs speed, see the throughput appendix in plan.md.
PPO_CONFIG = {
    "SEED": 76,
    "NUM_AGENTS": 10,
    "MAX_STEPS": 30,         # 50, 80
    "MAX_REWARD": False,
    "NUM_ENVS": 16,
    "NUM_STEPS": 60,         # 80, 120 Helps to have NUM_STEPS > MAX_STEPS
    "TOTAL_TIMESTEPS": 2e5,  # 5e5, 2e6
    "LR": 1e-3,
    "ANNEAL_LR": True,
    "LR_DEC_FAC": 1.0,       # LR-decay fraction in [0,1]: 1 -> anneal to 0 (default),
                             # 0 -> constant LR, f -> floor final LR at LR*(1-f).
                             # e.g. 0.75 keeps 25% of LR for late-breakout refinement.
    "UPDATE_EPOCHS": 4,
    "NUM_MINIBATCHES": 4,
    "GAMMA": 0.99,
    "GAE_LAMBDA": 0.95,
    "CLIP_EPS": 0.2,
    "ENT_COEF": 0.05,
    "VF_COEF": 0.5,
    "MAX_GRAD_NORM": 0.5,
    "ACTIVATION": "relu",
}

ALGO = "reinforce"           # or "ppo"


if __name__ == "__main__":
    # target = ghz_target(10)
    # target_string = "ghz"
    target = SURFACE9_ZERO
    target_string = "surface"
    graph_string = "a2a"          # "a2a" all-to-all, or "nn" nearest-neighbour chain

    n = len(target)
    graph = all_to_all(n) if graph_string == "a2a" else nearest_neighbour(n)
    target_string += f"_{graph_string}"

    if ALGO == "reinforce":
        import reinforce as algo
        config = REINFORCE_CONFIG
    else:
        import PPO as algo
        config = PPO_CONFIG

    env = CliffordEnv(target, max_steps=config["MAX_STEPS"], graph=graph,
                      similarity=jaccard_similarity,
                      shaping=max_reward if config["MAX_REWARD"] else difference_reward,
                      gate_cost=0.01)
    outs = train_agents(env, config, algo) # every element of outs has leading axis of size n_agents from vmap

    folder = f"Results/{target_string}_{env.n}"
    run_policy(env, outs["params"], algo.make_policy(config, env), folder)
    plot_training(outs["metrics"], folder)
    save_run(env, config, folder)
