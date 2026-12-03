"""CliffordEnv: prepare a target stabilizer state from |0>^n with H, S and CNOT gates.

    observation : flattened canonical tableau, and best_sim
    action      : one gate as an index into env.actions
    reward      : shaping(sim, prev_sim, best_sim) - (the cost of the gate) - gate_cost, see the
                  reward functions below; on success also + success_bonus; plus
                  extra_reward(state, next_state, success) if one is given
    episode end : the exact target state (bits and signs), or max_steps gates

info["depth"] is the depth of the finished circuit: the number of layers when every gate runs as
early as possible (each qubit does at most one gate per layer).

sim is the similarity of the state to the target (1.0 = the target), prev_sim its value
before the gate, and best_sim the highest similarity so far in the episode.

    difference_reward : reward = sim - prev_sim
    max_reward        : reward = max(0, sim - best_sim)    (only new records pay)

Why best_sim is in the observation.  A state s is Markov if, given s and the action a,
the next state s' and the reward r do not depend on anything earlier:
    P(s', r | s, a, history) = P(s', r | s, a)
Under difference_reward the tableau alone is Markov.  Under max_reward it is not:
two paths can reach the same tableau with different best_sim, and then the same gate
earns different (max_)rewards.  Adding best_sim to the observation fixes this.
(Under difference_reward best_sim is unused and harmless.)

The env keeps no state of its own: everything that changes lives in CliffordState,
so reset_env and step_env can be jitted and vmapped over many environments.
"""

import jax.numpy as jnp
from flax import struct

from envs.tableau import (GATE_NAMES, zero_state_tableau, apply_gate, canonicalize,
                          flatten_tableau, parse_target)


# ── Rewards ──────────────────────────────────────────────────────────────────
# A reward has two parts, kept apart so each can be swapped on its own:
#
#     similarity(tableau_canon, target_canon) -> float in [0, 1]
#         how close the current state is to the target (1.0 = the target)
#     shaping(sim, prev_sim, best_sim) -> reward
#         how the similarity becomes the step reward.  sim is the similarity after the
#         gate, prev_sim before it, and best_sim the highest similarity reached before
#         this gate in the episode (the start state included).
#
# In the similarities below, v1 and v2 are the flattened canonical tableaus of the state
# and of the target: 0/1 vectors of length 2n^2 + n.  Each is 1.0 exactly at the target.

# ── Similarity ───────────────────────────────────────────────────────────────
def euclidean_similarity(tableau_canon, target_canon):
    """1 - |v1 - v2| / (2 max(|v1|, |v2|)), with |.| the Euclidean length."""
    v1 = flatten_tableau(tableau_canon)
    v2 = flatten_tableau(target_canon)
    return 1 - jnp.linalg.norm(v1 - v2) / (2 * jnp.maximum(jnp.linalg.norm(v1), jnp.linalg.norm(v2)) + 1e-8)


def cosine_similarity(tableau_canon, target_canon):
    """v1 . v2 / (|v1| |v2|): the cosine of the angle between v1 and v2."""
    v1 = flatten_tableau(tableau_canon)
    v2 = flatten_tableau(target_canon)
    return jnp.dot(v1, v2) / (jnp.linalg.norm(v1) * jnp.linalg.norm(v2) + 1e-8)


def hamming_similarity(tableau_canon, target_canon):
    """The fraction of positions where v1 and v2 agree."""
    v1 = flatten_tableau(tableau_canon)
    v2 = flatten_tableau(target_canon)
    return jnp.mean(v1 == v2)


def jaccard_similarity(tableau_canon, target_canon):
    """(number of 1s in both v1 and v2) / (number of 1s in v1 or v2)."""
    v1 = flatten_tableau(tableau_canon)
    v2 = flatten_tableau(target_canon)
    return jnp.sum(v1 & v2) / (jnp.sum(v1 | v2) + 1e-8)


def exact_similarity(tableau_canon, target_canon):
    """1.0 if the two canonical tableaus are equal, bits and signs, else 0.0: a reward only at
    the target.  Written by the students (notebook Part 1.4); RL_stab_problems/ has a stub."""
    raise NotImplementedError("Write this function in tutorial.ipynb and pass it to the env.")


# ── Shaping ──────────────────────────────────────────────────────────────────
def difference_reward(sim, prev_sim, best_sim):
    """
    The change in similarity.  best_sim is unused.
    An episode's total reward is (final similarity) - (starting similarity).
    """
    return sim - prev_sim


def max_reward(sim, prev_sim, best_sim):
    """
    Reward only new records: how far sim rises above the best similarity so far.

        reward = max(0, sim - best_sim)

    A gate that lowers the similarity earns 0, not a negative reward, and climbing
    back up to the old best earns 0 too.

        sim        0.40 (start)   0.30   0.36   0.45
        best_sim                  0.40   0.40   0.40
        reward                    0      0      0.05
        (difference_reward:      -0.10  +0.06  +0.09)

    An episode's total reward is (best similarity reached) - (starting similarity).
    An episode that reaches the target gets the same total as under difference_reward;
    the two differ only when an episode times out below its best.
    """
    return jnp.maximum(0.0, sim - best_sim)


# ── Environment ──────────────────────────────────────────────────────────────
@struct.dataclass
class CliffordState:
    tableau:        tuple        # (x, z, r), always in canonical form
    step_count:     jnp.ndarray  # ()  int32
    prev_sim:       jnp.ndarray  # ()  float32, similarity of tableau to the target
    best_sim:       jnp.ndarray  # ()  float32, highest similarity so far this episode
    layer:          jnp.ndarray  # (n,) int32, the layer of the last gate on each qubit (0: none)
    episode_return: jnp.ndarray  # ()  float32


class CliffordEnv:
    def __init__(self, target, max_steps=30, shaping=max_reward,
                 similarity=jaccard_similarity, graph=None, cost=None, edge_cost=None,
                 gate_cost=0.0, success_bonus=0.5, extra_reward=None):
        """
        target       : stabilizer generators of the target state, e.g. ["+XX", "+ZZ"]
        max_steps    : gates per episode before a timeout
        shaping      : max_reward or difference_reward (above)
        similarity   : one of the ..._similarity functions above
        graph        : CNOT edges (control, target); default all-to-all
        cost         : {gate name: cost}, e.g. {"CX": 0.05}: subtracted from the reward every time
                       a gate of that name is applied.  Gates left out cost nothing.  Default none.
        edge_cost    : {(q1, q2): cost}: an extra cost for a CNOT on that edge, in either
                       direction, e.g. {(1, 4): 0.05}.  Default none.
        gate_cost    : subtracted from the reward for every gate
        success_bonus: added to the reward when the gate reaches the target
        extra_reward : a function f(state, next_state, success) whose value is added to the
                       reward of every gate: the CliffordStates before and after the gate, and
                       True if the gate reaches the target.  It runs under jax.jit.  Default none.
        """
        self.target_strings = list(target)
        self.target     = canonicalize(parse_target(target))   # the only canonicalize outside step_env
        self.n          = len(target)
        self.max_steps  = max_steps
        self.shaping    = shaping
        self.similarity = similarity
        self.gate_cost     = gate_cost
        self.success_bonus = success_bonus
        self.extra_reward  = extra_reward

        if graph is None:
            # all-to-all:
            graph = [(i, j) for i in range(self.n) for j in range(self.n) if i != j]
            # Nearest-neighbour chain, bidirectional CNOT: offering both helps convergence a lot.  
            # graph = []
            # for i in range(self.n - 1):
            #     graph += [(i, i + 1), (i + 1, i)]
        self.graph = graph

        # actions[a] = (gate_id, q1, q2), gate_id as in tableau.GATE_NAMES (0 H, 1 S, 2 CX)
        actions  = [[0, q, 0] for q in range(self.n)]
        actions += [[1, q, 0] for q in range(self.n)]
        actions += [[2, c, t] for (c, t) in self.graph]
        self.actions = jnp.array(actions, dtype=jnp.int32)

        # cost and edge_cost become one number per action, which step_env subtracts.
        self.cost      = dict(cost or {})
        self.edge_cost = {tuple(sorted(edge)): c for edge, c in (edge_cost or {}).items()}
        assert set(self.cost) <= set(GATE_NAMES), f"cost: the gate names are {GATE_NAMES}"
        edges = {tuple(sorted(edge)) for edge in self.graph}
        assert set(self.edge_cost) <= edges, "edge_cost: every edge must be in graph"
        action_cost = []
        for gate_id, q1, q2 in actions:
            name  = GATE_NAMES[gate_id]
            price = self.cost.get(name, 0.0)
            if name == "CX":
                price += self.edge_cost.get(tuple(sorted((q1, q2))), 0.0)
            action_cost.append(price)
        self.action_cost = jnp.array(action_cost, dtype=jnp.float32)

        # |0>^n is already canonical, so a reset needs no canonicalize.
        self._start_tableau  = zero_state_tableau(self.n)
        self._start_sim      = jnp.float32(self.similarity(self._start_tableau, self.target))

    def action_dim(self):
        return int(self.actions.shape[0])

    def observation_dim(self):
        # tableau x and z parts : n ** 2 each
        # tableau r (sign) : n
        # best_sim : 1
        return 2 * self.n ** 2 + self.n + 1

    def _obs(self, state):
        # max_reward depends on best_sim, so the agent sees it too.
        return jnp.append(flatten_tableau(state.tableau).astype(jnp.float32), state.best_sim)

    def reset_env(self):
        state = CliffordState(
            tableau        = self._start_tableau,
            step_count     = jnp.array(0,   dtype=jnp.int32),
            prev_sim       = self._start_sim,
            best_sim       = self._start_sim,
            layer          = jnp.zeros(self.n, dtype=jnp.int32),
            episode_return = jnp.array(0.0, dtype=jnp.float32),
        )
        return self._obs(state), state

    def step_env(self, key, state, action):
        """key is unused (the env is deterministic); PPO passes one per env."""
        gate_id, q1, q2 = self.actions[action]
        tableau = canonicalize(apply_gate(state.tableau, gate_id, q1, q2))  # once per step

        # The gate runs one layer after the last gate on its qubits (q2 only for a CX).
        is_cx = gate_id == 2
        new   = jnp.where(is_cx, jnp.maximum(state.layer[q1], state.layer[q2]), state.layer[q1]) + 1
        layer = state.layer.at[q1].set(new)
        layer = jnp.where(is_cx, layer.at[q2].set(new), layer)
        depth = layer.max()

        sim    = jnp.float32(self.similarity(tableau, self.target))
        reward = self.shaping(sim, state.prev_sim, state.best_sim) - self.action_cost[action] - self.gate_cost
        step_count = state.step_count + 1

        # Success = the exact target state: canonical forms equal, bits and signs.
        success = (jnp.array_equal(tableau[0], self.target[0])
                   & jnp.array_equal(tableau[1], self.target[1])
                   & jnp.array_equal(tableau[2], self.target[2]))
        reward = reward + success * self.success_bonus
        done = success | (step_count >= self.max_steps)

        next_state = CliffordState(
            tableau        = tableau,
            step_count     = step_count,
            prev_sim       = sim,
            best_sim       = jnp.maximum(state.best_sim, sim),
            layer          = layer,
            episode_return = state.episode_return,      # this gate's reward is added below
        )
        if self.extra_reward is not None:
            reward = reward + self.extra_reward(state, next_state, success)
        state = next_state.replace(episode_return=state.episode_return + reward)
        info = {
            # Non-zero only on the last step of an episode, so episode ends are easy to find.
            "episode_return": jnp.where(done, state.episode_return, 0.0),
            "episode_length": jnp.where(done, step_count, 0),
            "success":        success,
            "depth":          jnp.where(done, depth, 0),
        }
        return self._obs(state), state, reward, done, info
