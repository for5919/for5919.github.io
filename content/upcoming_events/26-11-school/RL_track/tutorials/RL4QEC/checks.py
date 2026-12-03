"""Tests for the functions you write in the notebook.

Each check_... runs your function on a few small inputs, compiled with jax.jit where the env
compiles it too, and compares the result with the stored answer.  It prints "... passed", or
stops with an AssertionError that names the input, your result and the expected one.
"""

import numpy as np
import jax
import jax.numpy as jnp

from envs.tableau import canonicalize, parse_target
from envs.flag_env import FlagEnv


def _check(ok, what, got, want):
    assert ok, f"{what}: got {got}, expected {want}"


# ── Part 1 ───────────────────────────────────────────────────────────────────
def check_exact_similarity(fn):
    target = canonicalize(parse_target(["+XXX", "+ZZI", "+IZZ"]))      # GHZ-3
    cases = [(["+XXX", "+ZZI", "+IZZ"], 1.0, "GHZ-3 itself"),
             (["+ZIZ", "+XXX", "+IZZ"], 1.0, "GHZ-3, other generators"),
             (["-XXX", "+ZZI", "+IZZ"], 0.0, "GHZ-3 with the sign of XXX flipped"),
             (["+ZII", "+IZI", "+IIZ"], 0.0, "|000>")]
    f = jax.jit(fn)
    for strings, want, what in cases:
        got = float(f(canonicalize(parse_target(strings)), target))
        _check(np.isclose(got, want), f"exact_similarity({what}, GHZ-3)", got, want)
    print("exact_similarity: all checks passed")


# ── Part 3 ───────────────────────────────────────────────────────────────────
def check_returns_to_go(fn):
    cases = [([1.0, 2.0, 3.0], 1.0, [6.0, 5.0, 3.0]),
             ([0.1, 0.0, -0.2, 0.5], 1.0, [0.4, 0.3, 0.3, 0.5]),
             ([1.0, 1.0, 1.0], 0.5, [1.75, 1.5, 1.0])]
    for rewards, gamma, want in cases:
        got = list(np.round(np.asarray(fn(rewards, gamma), float), 6))
        _check(np.allclose(got, want), f"returns_to_go({rewards}, gamma={gamma})", got, want)
    print("returns_to_go: all checks passed")


# ── Part 8 ───────────────────────────────────────────────────────────────────
# Goto's Steane |0>_L encoder (Sci. Rep. 6, 19578 (2016)) on qubits 0..6; the flag is qubit 7.
# Its stabilizers have supports {0,1,4,5}, {0,2,4,6}, {3,4,5,6}; {0,5,6} carries a logical Z.
GOTO_ENCODER = ([("H", (q,)) for q in (1, 2, 3)]
                + [("CX", ct) for ct in ((1, 0), (3, 5), (2, 6), (1, 4), (2, 0), (3, 6), (1, 5), (6, 4))])

# name : (gates after the encoder, naive score, preserved, fault_score)
FLAG_CASES = {
    "no gates":              ([],                                                0.0,    True,  0.0),
    "H on the flag":         ([("H", 7)],                                        0.0,    False, 0.0),
    "H S S H on the flag":   ([("H", 7), ("S", 7), ("S", 7), ("H", 7)],          0.0,    True,  0.0),
    "H S S H, then CX 7->0": ([("H", 7), ("S", 7), ("S", 7), ("H", 7), ("CX", 7, 0)], 0.0, False, 0.0),
    "CX 0->7":               ([("CX", 0, 7)],                                    8 / 29, False, 0.0),
    "CX 0,5,6 -> 7":         ([("CX", 0, 7), ("CX", 5, 7), ("CX", 6, 7)],        1.0,    True,  1.0),
    "CX 0,1,4 -> 7":         ([("CX", 0, 7), ("CX", 1, 7), ("CX", 4, 7)],        1.0,    False, 0.0),
    "CX 3,4,5,6 -> 7":       ([("CX", 3, 7), ("CX", 4, 7), ("CX", 5, 7), ("CX", 6, 7)], 8 / 29, True, 8 / 29),
    "CX 7 -> 0,1,2":         ([("CX", 7, 0), ("CX", 7, 1), ("CX", 7, 2)],        0.0,    True,  0.0),
}


def _flag_states(score):
    """{case name: FlagState after Goto's encoder and the case's gates}, the env using score."""
    env  = FlagEnv(GOTO_ENCODER, n_anc=1, max_steps=8, score=score)
    rows = [tuple(int(v) for v in a) for a in env.actions]
    ids  = {"H": 0, "S": 1, "CX": 2}
    step = jax.jit(env.step_env)
    states = {}
    for name, (gates, *_) in FLAG_CASES.items():
        _, state = env.reset_env()
        for g in gates:
            a = rows.index((ids[g[0]], g[1], g[2] if g[0] == "CX" else 0))
            _, state, *_ = step(None, state, a)
        states[name] = state
    return env, states


def _check_score(fn, column, label):
    env, states = _flag_states(fn)
    for name, state in states.items():
        got, want = float(state.prev_sim), FLAG_CASES[name][column]
        _check(np.isclose(got, want, atol=1e-5), f"{label}, Goto's encoder + {name}", round(got, 6), round(want, 6))
    print(f"{label}: all checks passed")


def check_naive_score(fn):
    _check_score(fn, 1, "naive_score")


def check_preserved(fn):
    env, states = _flag_states(lambda *args: jnp.float32(0.0))
    f = jax.jit(fn, static_argnums=2)
    for name, state in states.items():
        got, want = bool(f(state.tableau, env._start_tableau, env.n_data)), FLAG_CASES[name][2]
        _check(got == want, f"preserved, Goto's encoder + {name}", got, want)
    print("preserved: all checks passed")


def check_fault_score(fn):
    _check_score(fn, 3, "fault_score")
