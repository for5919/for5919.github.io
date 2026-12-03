"""FlagEnv: make a |0>_L encoder fault tolerant against one fault, with flag qubits.

The encoder is given and fixed (e.g. a Steane |0>_L encoder found by logical_state_preparation.py
and pasted into logical_state_flag_preparation.py).  After it, the agent builds a circuit
on the data and n_anc ancilla qubits, one gate at a time, as in CliffordEnv:

    H, S : on every ancilla (none on the data: there they could only spoil the encoded state)
    CX   : on every edge (control, target) of graph; by default every data-ancilla pair and
           every ancilla pair, both directions

Every ancilla starts in |0> and is measured in Z at the end.  An X error that reaches an ancilla
flips its readout: the error is detected and the state is thrown away.

A fault is one Pauli error at one place in the circuit: an X right after a qubit is prepared,
or any Pauli on a gate's qubits right after the gate (3 after H or S, 15 after a CX), in the
encoder or in the agent's gates.  The env keeps a table with one row per fault: the x and z bits
of that fault pushed to the current end of the circuit.

The sim is fault_score in envs/rewards_flag.py:

    sim         : 1 - missed / S0 if preserved, else 0; missed = the number of harmful faults no
                  ancilla catches, S0 = that number for the bare encoder; preserved = without
                  faults, the agent's circuit leaves the data in the encoder's state, signs
                  included, and every ancilla in a Z eigenstate (fixed readout)
    success     : sim == 1
    reward      : shaping(sim, prev_sim, best_sim) - gate_cost;
                  on success also + success_bonus
    observation : the canonical tableau of the fault-free state, flattened, and best_sim
    episode end : success, or max_steps gates

depth is the number of layers of the whole circuit, encoder and the agent's gates, when every gate
runs as early as possible (each qubit does at most one gate per layer), as in CliffordEnv.

The tableau does not fix the faults: two circuits that prepare the same state can leave
different faults.  The agent sees its progress on the faults only through best_sim.
"""

import numpy as np
import jax
import jax.numpy as jnp
from flax import struct

from envs.tableau import GATE_NAMES, zero_state_tableau, apply_gate, canonicalize, flatten_tableau
from envs.Clifford_env import max_reward
from envs.rewards_flag import missed_faults, fault_score


def gate_faults(gate_id, q1, q2, n):
    """The faults right after one gate, as 15 rows of X and Z bits on n qubits.

    H, S : X, Y or Z on q1 (3 faults; the other 12 rows stay empty, i.e. no error)
    CX   : every Pauli on (q1, q2) except II (15 faults)
    Every gate gets 15 rows, so that every gate fills a block of the same size in the table.
    """
    if GATE_NAMES[gate_id] == "CX":
        qubits, paulis = (q1, q2), [a + b for a in "IXYZ" for b in "IXYZ"][1:]  # "IX", ..., "ZZ"
    else:
        qubits, paulis = (q1,), ["X", "Y", "Z"]
    fx = np.zeros((15, n), bool)
    fz = np.zeros((15, n), bool)
    for k, pauli in enumerate(paulis):  # e.g. pauli = "XZ": X on q1, Z on q2
        for q, p in zip(qubits, pauli): # [ (qubit in the gate, pauli on that qubit) for qubit in qubits ]
            fx[k, q] = p in "XY"        # Y = X and Z together
            fz[k, q] = p in "ZY"
    return fx, fz


def push_faults_one_gate(fx, fz, gate_id, q1, q2):
    """Push every fault in the table through one more gate, specified by gate_id.

    fx, fz : (number of faults, n) bool, row k = x and z bits of fault k at the current end
    gate_id: 0 H, 1 S on q1; 2 CX(q1 -> q2), as in tableau.GATE_NAMES
    """
    def h(f):
        fx, fz = f
        return fx.at[:, q1].set(fz[:, q1]), fz.at[:, q1].set(fx[:, q1])
    def s(f):
        fx, fz = f
        return fx, fz.at[:, q1].set(fz[:, q1] ^ fx[:, q1])
    def cx(f):
        fx, fz = f
        return fx.at[:, q2].set(fx[:, q2] ^ fx[:, q1]), fz.at[:, q1].set(fz[:, q1] ^ fz[:, q2])
    return jax.lax.switch(gate_id, [h, s, cx], (fx, fz))


@struct.dataclass
class FlagState:
    tableau:        tuple        # (x, z, r) of the fault-free state, canonical
    fx:             jnp.ndarray  # (number of faults, n) X bits of every fault, at the current end
    fz:             jnp.ndarray  # (number of faults, n) Z bits
    step_count:     jnp.ndarray  # () int32
    prev_sim:       jnp.ndarray  # () float32
    best_sim:       jnp.ndarray  # () float32
    layer:          jnp.ndarray  # (n,) int32, the layer of the last gate on each qubit (0: none)
    episode_return: jnp.ndarray  # () float32


class FlagEnv:
    def __init__(self, encoder, n_anc=2, graph=None, max_steps=8, score=fault_score,
                 shaping=max_reward, success_bonus=1.0, gate_cost=0.01):
        """
        encoder      : [(name, qubits), ...] with H, S, CX on the data qubits 0..n_data-1; it
                       must prepare a state that Z errors cannot harm, e.g. a CSS |0>_L
        n_anc        : ancilla qubits n_data .. n_data + n_anc - 1
        graph        : CX edges (control, target); default every data-ancilla pair and every
                       ancilla pair, both directions
        score        : any function (tableau, start_tableau, fx, fz, gx_data, gz_data, S0) -> sim,
                       1.0 when solved (default: fault_score in envs/rewards_flag.py)
        shaping      : max_reward or difference_reward (envs/Clifford_env.py)
        success_bonus: added to the reward when the gate solves the task
        gate_cost    : subtracted from the reward for every gate
        """
        self.encoder   = list(encoder)
        self.n_data    = 1 + max(q for _, qs in self.encoder for q in qs)
        self.n_anc     = n_anc
        self.n         = self.n_data + n_anc
        self.max_steps = max_steps
        self.score     = score
        self.shaping   = shaping
        self.success_bonus = success_bonus
        self.gate_cost     = gate_cost

        data, anc = range(self.n_data), range(self.n_data, self.n)
        if graph is None:
            graph  = [e for d in data for a in anc for e in ((d, a), (a, d))]
            graph += [(a, b) for a in anc for b in anc if a != b]
        self.graph = list(graph)

        # actions[a] = (gate_id, q1, q2), gate_id as in tableau.GATE_NAMES (0 H, 1 S, 2 CX)
        actions  = [[0, a, 0] for a in anc]
        actions += [[1, a, 0] for a in anc]
        actions += [[2, c, t] for (c, t) in self.graph]
        self.actions = jnp.array(actions, dtype=jnp.int32)

        # The faults of every action, made once here: action a puts action_fx[a], action_fz[a]
        # into its 15 rows of the fault table.  Shape (number of actions, 15, n).
        faults = [gate_faults(g, q1, q2, self.n) for g, q1, q2 in actions]
        self.action_fx = jnp.array([fx for fx, _ in faults])
        self.action_fz = jnp.array([fz for _, fz in faults])

        # Fault table: rows 0..n-1 an X right after each qubit is prepared, then 15 rows for
        # every encoder gate, then 15 rows for every gate of the agent.  All rows exist from the
        # start (JAX needs arrays of a fixed size); a gate's rows stay empty until it is placed.
        n_rows = self.n + 15 * (len(self.encoder) + max_steps)
        fx = jnp.zeros((n_rows, self.n), bool).at[:self.n].set(jnp.eye(self.n, dtype=bool))
        fz = jnp.zeros((n_rows, self.n), bool)

        # Run the encoder on the fault-free tableau, on the fault table and on the layers.
        tableau = zero_state_tableau(self.n)
        layer   = np.zeros(self.n, dtype=np.int32)
        for i, (name, qs) in enumerate(self.encoder):
            gate_id, q1, q2 = GATE_NAMES.index(name), qs[0], qs[-1]
            tableau = apply_gate(tableau, gate_id, q1, q2)
            layer[list(qs)] = layer[list(qs)].max() + 1             # one layer after its qubits' last gate
            fx, fz  = push_faults_one_gate(fx, fz, gate_id, q1, q2)  # 1. old faults pass the gate
            new_fx, new_fz = gate_faults(gate_id, q1, q2, self.n)    # 2. the gate's own faults
            rows    = self.n + 15 * i + np.arange(15)
            fx, fz  = fx.at[rows].set(new_fx), fz.at[rows].set(new_fz)
        self._start_tableau = canonicalize(tableau)
        self._fx0, self._fz0 = fx, fz
        self._layer0 = jnp.array(layer)                         # the encoder's depth is its max
        self.first_row = self.n + 15 * len(self.encoder)        # the agent's first gate's rows

        # The stabilizers of the encoder's output, read off the tableau: if S stabilizes |psi>,
        # then U S U^dag stabilizes U|psi>, and the tableau applies this to every Z_q of
        # |0...0>.  Taking them from the circuit leaves no hand-written generators whose qubit
        # labels could disagree with it.  The score needs their X and Z bits on the data qubits.
        self.gx_data = jnp.array(self._start_tableau[0][:, :self.n_data], dtype=jnp.int32)
        self.gz_data = jnp.array(self._start_tableau[1][:, :self.n_data], dtype=jnp.int32)
        # The missed faults of the bare encoder: 29 for Goto's.  No ancilla is used yet, so
        # these are all its harmful faults.
        self.S0 = max(int(missed_faults(self._fx0, self._fz0, self.gx_data, self.gz_data).sum()), 1)
        self._start_sim = jnp.float32(self._sim(self._start_tableau, self._fx0, self._fz0))  # 0.0

    def action_dim(self):
        return int(self.actions.shape[0])

    def observation_dim(self):
        return 2 * self.n ** 2 + self.n + 1

    def _sim(self, tableau, fx, fz):
        return self.score(tableau, self._start_tableau, fx, fz, self.gx_data, self.gz_data, self.S0)

    def evaluate(self, actions):
        """The sim and the number of missed faults after the encoder and the gates in actions.
        missed 0 with sim 0 means the circuit does not preserve the state."""
        _, state = self.reset_env()
        for a in actions:
            _, state, _, _, _ = self.step_env(None, state, a)
        return {"sim": round(float(self._sim(state.tableau, state.fx, state.fz)), 4),
                "missed": int(missed_faults(state.fx, state.fz, self.gx_data, self.gz_data).sum())}

    def _obs(self, state):
        return jnp.append(flatten_tableau(state.tableau).astype(jnp.float32), state.best_sim)

    def reset_env(self):
        state = FlagState(
            tableau        = self._start_tableau,
            fx             = self._fx0,
            fz             = self._fz0,
            step_count     = jnp.array(0,   dtype=jnp.int32),
            prev_sim       = self._start_sim,
            best_sim       = self._start_sim,
            layer          = self._layer0,
            episode_return = jnp.array(0.0, dtype=jnp.float32),
        )
        return self._obs(state), state

    def step_env(self, key, state, action):
        """key is unused (the env is deterministic)."""
        gate_id, q1, q2 = self.actions[action]
        tableau = canonicalize(apply_gate(state.tableau, gate_id, q1, q2))
        fx, fz  = push_faults_one_gate(state.fx, state.fz, gate_id, q1, q2)  # 1. old faults pass the gate
        rows    = self.first_row + 15 * state.step_count + jnp.arange(15)
        fx      = fx.at[rows].set(self.action_fx[action])           # 2. the gate's own faults
        fz      = fz.at[rows].set(self.action_fz[action])

        # The gate runs one layer after the last gate on its qubits (q2 only for a CX).
        is_cx = gate_id == 2
        new   = jnp.where(is_cx, jnp.maximum(state.layer[q1], state.layer[q2]), state.layer[q1]) + 1
        layer = state.layer.at[q1].set(new)
        layer = jnp.where(is_cx, layer.at[q2].set(new), layer)
        depth = layer.max()

        sim     = self._sim(tableau, fx, fz)
        success = sim == 1.0
        reward  = self.shaping(sim, state.prev_sim, state.best_sim) - self.gate_cost
        reward  = reward + success * self.success_bonus
        step_count = state.step_count + 1
        done = success | (step_count >= self.max_steps)

        state = FlagState(
            tableau        = tableau,
            fx             = fx,
            fz             = fz,
            step_count     = step_count,
            prev_sim       = sim,
            best_sim       = jnp.maximum(state.best_sim, sim),
            layer          = layer,
            episode_return = state.episode_return + reward,
        )
        info = {
            # Non-zero only on the last step of an episode, so episode ends are easy to find.
            "episode_return": jnp.where(done, state.episode_return, 0.0),
            "episode_length": jnp.where(done, step_count, 0),
            "success":        success,
            "depth":          jnp.where(done, depth, 0),
        }
        return self._obs(state), state, reward, done, info
