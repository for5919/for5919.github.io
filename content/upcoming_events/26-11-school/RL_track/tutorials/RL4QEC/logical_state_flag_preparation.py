"""Find flag circuits that make a given |0>_L encoder fault tolerant, with reinforcement learning.

    python logical_state_flag_preparation.py

Paste the encoder into ENCODER first.  Trains NUM_AGENTS agents at once, then draws the circuit
(encoder + flags) of every agent whose circuit is fault tolerant and keeps the encoded state.
Circuits, training plots and both configs go to Results/flag_<CODE>_<graph>_<n_anc>/.
"""

from envs.flag_env import FlagEnv
from envs.rewards_flag import fault_score
from envs.Clifford_env import max_reward, difference_reward
from training import train_agents, run_policy, plot_training, save_flag_run
from circuit_utilities import decode_actions


# The encoder: paste the gate list from Results/<run>/circuit_<agent>.txt of a
# logical_state_preparation.py run (circuit.txt for a greedy run).  Z errors must not harm the
# state it prepares, e.g. a CSS |0>_L such as STEANE_ZERO.
CODE    = "surface9"           # names the results folder
# e.g. [('H', (1,)), ('CX', (1, 0)), ...]
ENCODER = [('H', (2,)), ('H', (0,)), ('H', (7,)), ('H', (6,)), ('CX', (6, 5)), ('CX', (7, 6)), ('CX', (0, 1)), ('CX', (2, 1)), ('CX', (2, 3)), ('CX', (3, 4)), ('CX', (5, 4)), ('CX', (6, 7)), ('CX', (7, 8)), ('CX', (1, 0)), ('CX', (6, 7)), ('CX', (1, 2))]

N_ANC = 1                    # ancilla (flag) qubits for graph "a2a", after the data qubits

# The measure qubits of the rotated d=3 surface code, for graph "nn": ancilla 9 + i sits on
# plaquette i (data labels on the 3x3 grid, as in SURFACE9_ZERO in logical_state_preparation.py).
SURFACE9_PLAQUETTES = [(1, 2, 4, 5), (3, 4, 6, 7), (0, 3), (5, 8),     # Z checks
                       (0, 1, 3, 4), (4, 5, 7, 8), (1, 2), (6, 7)]     # X checks


def data_ancilla_all_to_all(n_data, n_anc):
    """CX edges (control, target) between every data qubit and every ancilla and between the
    ancillas, both directions.  No data-data edges: the encoder is fixed."""
    data, anc = range(n_data), range(n_data, n_data + n_anc)
    graph  = [e for d in data for a in anc for e in ((d, a), (a, d))]
    graph += [(a, b) for a in anc for b in anc if a != b]
    return graph


def data_ancilla_surface9_nn(plaquettes, n_data):
    """CX edges between ancilla n_data + i and the data qubits of plaquette i, both directions."""
    return [e for i, p in enumerate(plaquettes) for d in p for e in ((d, n_data + i), (n_data + i, d))]


# training = NUM_UPDATES updates, one after another
#   └─ one update = NUM_ENVS episodes played in parallel, then one Adam step
#        └─ one episode = up to MAX_STEPS gates, starting right after the encoder
REINFORCE_CONFIG = {
    "SEED": 76,
    "NUM_AGENTS": 10,        # independent agents trained at once, one seed each
    "MAX_STEPS": 120,         # gates per episode
    "MAX_REWARD": True,      # reward shaping: max_reward, or difference_reward if False
    "NUM_ENVS": 64,          # episodes per update
    "NUM_UPDATES": 1000,
    "LR": 1e-3,
    "GAMMA": 0.99,
    "ENT_COEF": 0.01,
}

PPO_CONFIG = {
    "SEED": 76,
    "NUM_AGENTS": 10,
    "MAX_STEPS": 10,
    "MAX_REWARD": True,
    "NUM_ENVS": 16,
    "NUM_STEPS": 40,         # helps to have NUM_STEPS > MAX_STEPS
    "TOTAL_TIMESTEPS": 1e5,
    "LR": 1e-3,
    "ANNEAL_LR": True,
    "LR_DEC_FAC": 1.0,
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
    encoder, code = ENCODER, CODE
    graph_string = "nn"                    # "a2a" data-ancilla all-to-all, or "nn" the surface-9 lattice

    n_data = 1 + max(q for _, qs in encoder for q in qs)
    if graph_string == "a2a":
        n_anc, graph = N_ANC, data_ancilla_all_to_all(n_data, N_ANC)
    else:
        n_anc, graph = len(SURFACE9_PLAQUETTES), data_ancilla_surface9_nn(SURFACE9_PLAQUETTES, n_data)
    code += f"_{graph_string}"

    if ALGO == "reinforce":
        import reinforce as algo
        config = REINFORCE_CONFIG
    else:
        import PPO as algo
        config = PPO_CONFIG

    env = FlagEnv(encoder, n_anc=n_anc, graph=graph, max_steps=config["MAX_STEPS"], score=fault_score,
                  shaping=max_reward if config["MAX_REWARD"] else difference_reward)
    outs = train_agents(env, config, algo) # every element of outs has leading axis of size n_agents from vmap

    folder = f"Results/flag_{code}_{env.n_anc}"
    circuits = run_policy(env, outs["params"], algo.make_policy(config, env), folder)
    for i, actions in circuits.items():
        print(f"agent {i}: {env.evaluate(actions)}  {decode_actions(env, actions)}")
    plot_training(outs["metrics"], folder)
    save_flag_run(env, config, folder)
