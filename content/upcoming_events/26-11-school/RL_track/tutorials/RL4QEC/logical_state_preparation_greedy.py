"""Find a circuit that prepares a target stabilizer state by greedy search: at every step, keep the
gate whose next state is most similar to the target.  Circuit, similarity plot and configs go to
Results/<target_string>_<n>/, where target_string ends in _a2a (all-to-all) or _nn (nearest-neighbour chain).
"""

import os

import numpy as np
import matplotlib.pyplot as plt

from envs.Clifford_env import CliffordEnv, jaccard_similarity
from greedy import greedy_search, save_run
from circuit_utilities import decode_actions, draw_circuit
from logical_state_preparation import ghz_target, STEANE_ZERO, SURFACE9_ZERO, SURFACE25_ZERO
from logical_state_preparation import all_to_all, nearest_neighbour


GREEDY_CONFIG = {
    "NUM_STEPS": 140,        # gates tried at most
}

if __name__ == "__main__":
    target = ghz_target(10)   # or SURFACE9_ZERO, SURFACE25_ZERO
    target_string = "ghz_greedy"
    # target = STEANE_ZERO
    # target_string = "steane_greedy"
    graph_string = "a2a"         # "a2a" all-to-all, or "nn" nearest-neighbour chain

    n = len(target)
    graph = all_to_all(n) if graph_string == "a2a" else nearest_neighbour(n)
    target_string += f"_{graph_string}"

    config = GREEDY_CONFIG

    # Greedy ranks gates by similarity only, so the reward settings (shaping, gate_cost) play no role.
    env = CliffordEnv(target, max_steps=config["NUM_STEPS"], graph=graph, similarity=jaccard_similarity)

    traj = greedy_search(env, config)

    # greedy_search always runs NUM_STEPS steps; the circuit ends at the first success.
    success = np.asarray(traj["success"])
    n_gates = int(success.argmax()) + 1 if success.any() else config["NUM_STEPS"] # argmax on a True/False array returns the index of the first True.
    actions = np.asarray(traj["action"])[:n_gates].tolist()
    sims    = np.asarray(traj["sim"])[:n_gates]   # similarity after each chosen gate
    if success.any():
        print(f"Greedy search worked in {n_gates} gates.")
    else:
        print(f"Greedy search did not work in {n_gates} gates.")
    print(decode_actions(env, actions))

    folder = f"Results/{target_string}_{env.n}"
    os.makedirs(folder, exist_ok=True)
    draw_circuit(env, actions, filename=f"{folder}/circuit.png")
    with open(f"{folder}/circuit.txt", "w") as f:            # the gate list, e.g. to paste as ENCODER
        f.write(repr(decode_actions(env, actions)) + "\n")   # into logical_state_flag_preparation.py

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(np.arange(1, n_gates + 1), sims, marker="o", ms=3)
    ax.set_xlabel("Gate")
    ax.set_ylabel("Similarity to the target")
    fig.tight_layout()
    fig.savefig(f"{folder}/similarity.png", bbox_inches="tight")
    plt.close(fig)

    save_run(env, config, folder)
