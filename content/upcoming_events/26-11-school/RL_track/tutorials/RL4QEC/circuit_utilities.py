"""Turn a list of actions (indices into env.actions) into a readable circuit.

    decode_actions(env, actions)  [("H", (0,)), ("CX", (0, 1)), ...]
    replay_circuit(env, actions)  the canonical tableau after each gate
    circuit_depth(env, actions)   the depth, as the env counts it
    draw_circuit(env, actions)    a matplotlib picture
"""

import jax
import matplotlib.pyplot as plt

from envs.tableau import GATE_NAMES, zero_state_tableau, apply_gate, canonicalize


def decode_actions(env, actions):
    """[(gate name, qubits), ...], e.g. [("H", (0,)), ("CX", (0, 1))]."""
    gates = []
    for a in actions:
        gate_id, q1, q2 = (int(v) for v in env.actions[a])
        name = GATE_NAMES[gate_id]
        gates.append((name, (q1, q2) if name == "CX" else (q1,)))
    return gates


def replay_circuit(env, actions):
    """Canonical tableaus of |0>^n and of the state after each gate: len(actions) + 1 of them."""
    tableau  = zero_state_tableau(env.n)
    tableaus = [tableau]
    for a in actions:
        tableau = canonicalize(apply_gate(tableau, *env.actions[a]))
        tableaus.append(tableau)
    return tableaus


def circuit_depth(env, actions):
    """The depth of a circuit, as the env counts it: replay the gates, read the last state's layers."""
    step = jax.jit(env.step_env)
    obs, state = env.reset_env()
    for a in actions:
        obs, state, reward, done, info = step(None, state, a)
    return int(state.layer.max())


def draw_circuit(env, actions, filename=None, before=()):
    """
    Draw the circuit with matplotlib (Qiskit-like colours); save it to filename, or show it.
    before: fixed gates [(name, qubits), ...] drawn ahead of the actions, e.g. FlagEnv.encoder.
    """
    BLUE  = 'blue'   # gate colour
    WHITE = 'white'  # label colour inside gates
    BLACK = 'black'  # wire and qubit-label colour

    n = env.n

    # Greedy column packing: earliest column where every wire the gate touches is free
    # (a CX line also covers the wires between control and target)
    last_col = [-1] * n
    placed = []                         # (col, name, qubits)
    for name, qubits in list(before) + decode_actions(env, actions):
        wires = range(min(qubits), max(qubits) + 1)
        col = max(last_col[q] for q in wires) + 1
        for q in wires:
            last_col[q] = col
        placed.append((col, name, qubits))

    n_cols = (max(p[0] for p in placed) + 1) if placed else 1

    # Layout constants (inches)
    W_LAB, W_COL, W_TAIL = 0.70, 0.75, 0.35
    H_WIRE, V_MAR        = 0.70, 0.35
    G_R                  = 0.22          # gate symbol radius / half-size

    fw = W_LAB + n_cols * W_COL + W_TAIL
    fh = V_MAR + (n - 1) * H_WIRE + V_MAR

    fig, ax = plt.subplots(figsize=(fw, fh))
    ax.set_xlim(0, fw)
    ax.set_ylim(-fh + V_MAR, V_MAR)
    ax.axis('off')

    def xc(col):   return W_LAB + (col + 0.5) * W_COL   # column centre x
    def yq(q):     return -(q * H_WIRE)                  # qubit y (q=0 top)

    # Qubit wires and labels
    x_end = W_LAB + n_cols * W_COL + W_TAIL - 0.05
    for q in range(n):
        ax.plot([W_LAB, x_end], [yq(q), yq(q)],
                color=BLACK, linewidth=1.5, zorder=1, solid_capstyle='round')
        ax.text(W_LAB - 0.08, yq(q), f'$q_{{{q}}}$',
                ha='right', va='center', fontsize=11)

    # Gate symbols
    for col, name, qubits in placed:
        x, y1 = xc(col), yq(qubits[0])

        if name in ("H", "S"):          # filled square with label
            sq = plt.Rectangle((x - G_R, y1 - G_R), 2*G_R, 2*G_R,
                               facecolor=BLUE, edgecolor=BLUE, zorder=3)
            ax.add_patch(sq)
            ax.text(x, y1, name, ha='center', va='center',
                    color=WHITE, fontsize=9, fontweight='bold', zorder=4)

        else:                           # CX: vertical line, control dot, target ⊕
            y2 = yq(qubits[1])
            ax.plot([x, x], [y1, y2],
                    color=BLUE, linewidth=1.5, zorder=2, solid_capstyle='round')
            ctrl = plt.Circle((x, y1), G_R * 0.40,
                              facecolor=BLUE, edgecolor=BLUE, zorder=4)
            ax.add_patch(ctrl)
            tgt = plt.Circle((x, y2), G_R,
                             facecolor=BLUE, edgecolor=BLUE, zorder=3)
            ax.add_patch(tgt)
            hw = G_R * 0.65
            ax.plot([x - hw, x + hw], [y2, y2],
                    color=WHITE, linewidth=1.5, zorder=4, solid_capstyle='round')
            ax.plot([x, x], [y2 - hw, y2 + hw],
                    color=WHITE, linewidth=1.5, zorder=4, solid_capstyle='round')

    plt.tight_layout(pad=0.1)
    if filename:
        fig.savefig(filename, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    else:
        plt.show()
    return fig
