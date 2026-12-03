"""SyndromeEnv: keep one logical qubit alive against X errors, using noisy check readings.

The code is a CSS code given by its Z checks (default: the Steane code).  Only X errors are
simulated, and the Z checks are the ones that see them.  Every step is one round of error
correction:

    1. action  : the agent applies X to one data qubit (actions 0..n-1), or does nothing (action n)
    2. noise   : every data qubit gets an X error with probability p
    3. readout : every Z check is measured; each reading is wrong (flipped) with probability p_m
    4. referee : decides whether the logical qubit is lost (below)

The residual is the X error on the data right now, from the noise and the agent's flips
together.  The agent never sees it, only the readings.

The referee reads the checks of the residual once more, this time without readout errors, and
applies the lightest X correction (the one on the fewest qubits) that gives these readings.  It
looks the correction up in a table built at the start.  If residual + correction flips Z_L,
the logical qubit is lost.  The referee only judges; it changes nothing.  It does what one
perfect last round of correction would do.

    observation : the readings of the last `window` rounds and the agent's flips in those
                  rounds, newest first, as one flat 0/1 vector
    reward      : -1 when the logical qubit is lost, else 0
    episode end : the logical qubit is lost, or max_steps rounds.  max_steps is only a cut, not
                  a goal: an agent that survives to it has info["success"] = True

Why the agent's flips are in the observation: a flip changes the next readings.  Without its
own flips the agent cannot tell its correction from a new error.

Why a window of several rounds: a misread lasts one round, while a data error stays until it is
corrected.  One round cannot tell them apart; two or three can.  The window is still a cut of the
history, so the observation is not Markov (see the note in Clifford_env.py): two histories that
differ only before the window look the same to the agent.

Time scales, in rounds.  n is the number of data qubits, m the number of checks, and gamma the
discount of the training algorithm.
    tau_1 = 1 / (n p + m p_m)   time between faults (a data error or a misread);
                                Steane with p = p_m = 0.02: 7 rounds
    tau_L                       time until a good agent loses the logical qubit: this needs two
                                faults close together, so tau_L grows as 1 / p^2
    H = 1 / (1 - gamma)         how far ahead the discounted return looks
Learning needs tau_1 <~ H <~ tau_L, H << max_steps, and enough losses in every update:
NUM_ENVS * max_steps of at least ten tau_L.

What the training metrics mean here:
    episode_length : rounds survived (at most max_steps)
    success        : survived to max_steps
    depth          : the number of flips the agent made in the episode
The logical error rate per round = losses / rounds played = (1 - success_rate) / episode_length.

Randomness: step_env draws the errors with its key, so it needs a real PRNG key.  PPO.py passes
one per env.  reinforce.py and training.greedy_episodes pass None, and step_env stops with an error.
"""

import itertools

import numpy as np
import jax
import jax.numpy as jnp
from flax import struct


# Steane code: Z checks and Z_L as in STEANE_ZERO (logical_state_preparation.py).
# Read as a binary number b0 + 2 b1 + 4 b2, the readings name the flipped qubit: qubit index + 1.
STEANE_Z_CHECKS  = ["ZIZIZIZ", "IZZIIZZ", "IIIZZZZ"]
STEANE_Z_LOGICAL = "ZZZZZZZ"

# Distance-3 rotated surface code, 3x3 grid (q = 3*row + col), as SURFACE9_ZERO.
SURFACE9_Z_CHECKS  = ["IZZIZZIII", "IIIZZIZZI", "ZIIZIIIII", "IIIIIZIIZ"]
SURFACE9_Z_LOGICAL = "ZZZIIIIII"


def parse_z_strings(strings):
    """["ZIZ", "IZZ"] -> [[1, 0, 1], [0, 1, 1]]: 1 where the string has a Z."""
    return np.array([[c == "Z" for c in s] for s in strings], dtype=np.int32)


def syndrome(errors, checks):
    """The check values for the X errors `errors` (n,) bool.  checks: (m, n) 0/1.
    A Z check and an X error anticommute on every shared qubit, so check j reads 1 when it shares
    an odd number of qubits with the errors."""
    return (checks @ errors.astype(jnp.int32)) % 2


def lookup_table(checks):
    """table[s] = the lightest X correction whose syndrome is s, for every syndrome s.
    The row index s is the syndrome read as a binary number: s_0 + 2 s_1 + 4 s_2 + ...
    Built once, in plain numpy: try corrections on 0 qubits, then 1, then 2, ..., and keep the first
    one found for each syndrome."""
    m, n   = checks.shape
    powers = 2 ** np.arange(m)
    table  = np.zeros((2 ** m, n), dtype=bool)
    found  = np.zeros(2 ** m, dtype=bool)
    for weight in range(n + 1):
        for qubits in itertools.combinations(range(n), weight):
            correction = np.zeros(n, dtype=bool)
            correction[list(qubits)] = True
            s = int(syndrome(correction, checks) @ powers)
            if not found[s]:
                table[s], found[s] = correction, True
        if found.all():
            break
    return table


@struct.dataclass
class SyndromeState:
    residual:       jnp.ndarray  # (n,) bool, the X error on the data now; hidden from the agent
    readings:       jnp.ndarray  # (window, m) bool, check readings of the last rounds, newest first
    flips:          jnp.ndarray  # (window, n) bool, the agent's flip in each of those rounds
    step_count:     jnp.ndarray  # () int32, rounds played
    n_flips:        jnp.ndarray  # () int32, flips the agent made this episode
    episode_return: jnp.ndarray  # () float32


class SyndromeEnv:
    def __init__(self, z_checks=STEANE_Z_CHECKS, z_logical=STEANE_Z_LOGICAL,
                 p=0.02, p_m=0.02, window=3, max_steps=200):
        """
        z_checks  : the code's Z checks, e.g. ["ZIZIZIZ", ...]; they see the X errors
        z_logical : Z_L, e.g. "ZZZZZZZ"; the logical qubit is lost when the referee's result flips it
        p         : probability of an X error on each data qubit in each round
        p_m       : probability that each check reading is wrong
        window    : rounds of readings (and of the agent's flips) in the observation
        max_steps : rounds per episode at most
        """
        self.z_checks  = list(z_checks)
        self.z_logical = z_logical
        self.p, self.p_m = p, p_m
        self.window    = window
        self.max_steps = max_steps

        checks       = parse_z_strings(self.z_checks)
        self.m, self.n = checks.shape
        self.checks  = jnp.array(checks)
        self.logical = jnp.array(parse_z_strings([z_logical])[0])
        self.table   = jnp.array(lookup_table(checks))
        self.powers  = jnp.array(2 ** np.arange(self.m))
        # Printable names of the actions: "X0" = flip qubit 0, ..., "wait" = do nothing.
        self.action_names = [f"X{q}" for q in range(self.n)] + ["wait"]

    def action_dim(self):
        return self.n + 1   # flip one of n qubits, or do nothing

    def observation_dim(self):
        return self.window * (self.m + self.n)

    def _obs(self, state):
        return jnp.concatenate([state.readings.ravel(), state.flips.ravel()]).astype(jnp.float32)

    def lost(self, residual):
        """The referee: True if the lightest correction for the residual's true syndrome
        leaves a logical X, i.e. residual + correction flips Z_L."""
        correction = self.table[syndrome(residual, self.checks) @ self.powers]
        return (self.logical @ (residual ^ correction).astype(jnp.int32)) % 2 == 1

    def reset_env(self):
        """No errors, and a history of clean rounds without flips."""
        state = SyndromeState(
            residual       = jnp.zeros(self.n, dtype=bool),
            readings       = jnp.zeros((self.window, self.m), dtype=bool),
            flips          = jnp.zeros((self.window, self.n), dtype=bool),
            step_count     = jnp.array(0,   dtype=jnp.int32),
            n_flips        = jnp.array(0,   dtype=jnp.int32),
            episode_return = jnp.array(0.0, dtype=jnp.float32),
        )
        return self._obs(state), state

    def step_env(self, key, state, action):
        """One round: the agent's flip, noise, readout, referee."""
        if key is None:
            raise ValueError("SyndromeEnv draws random errors, so step_env needs a PRNG key, "
                             "not None (reinforce.py and training.greedy_episodes pass None).")
        key_data, key_read = jax.random.split(key)

        # 1. The agent's flip: X on qubit `action`.  Action n (do nothing) matches no qubit.
        flip     = jnp.arange(self.n) == action
        residual = state.residual ^ flip

        # 2. Noise: an X on each data qubit with probability p.  Two X's on a qubit cancel.
        residual = residual ^ jax.random.bernoulli(key_data, self.p, (self.n,))

        # 3. Readout: the true check values, each flipped with probability p_m.
        reading = (syndrome(residual, self.checks) == 1) ^ jax.random.bernoulli(key_read, self.p_m, (self.m,))

        # 4. Referee.
        lost       = self.lost(residual)
        reward     = jnp.where(lost, -1.0, 0.0)
        step_count = state.step_count + 1
        success    = ~lost & (step_count >= self.max_steps)   # survived to the cut
        done       = lost | (step_count >= self.max_steps)

        state = SyndromeState(
            residual       = residual,
            # The newest round goes on top, the oldest drops out of the window.
            readings       = jnp.concatenate([reading[None], state.readings[:-1]]),
            flips          = jnp.concatenate([flip[None],    state.flips[:-1]]),
            step_count     = step_count,
            n_flips        = state.n_flips + (action < self.n),
            episode_return = state.episode_return + reward,
        )
        info = {
            # Non-zero only on the last step of an episode, so episode ends are easy to find.
            "episode_return": jnp.where(done, state.episode_return, 0.0),
            "episode_length": jnp.where(done, step_count, 0),
            "success":        success,
            "depth":          jnp.where(done, state.n_flips, 0),   # flips this episode
        }
        return self._obs(state), state, reward, done, info
