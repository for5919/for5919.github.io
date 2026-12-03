"""How FlagEnv scores a flag circuit: fault_score, built from missed_faults and preserved.

envs/flag_env.py simulates the circuit and its faults; fault_score turns the result into the sim.
FlagEnv takes it as the keyword argument score, so it can be swapped.

A fault is one Pauli error at one place in the circuit (see flag_env.py).  At the end it is

    harmful : its X part on the data has neither the syndrome of no error nor that of an X on
              one data qubit (Z errors never harm |0>_L)
    caught  : it ends with an X on some ancilla, which flips that ancilla's readout
    missed  : harmful and not caught

    S0        : number of missed faults of the bare encoder (29 for Goto's Steane encoder)
    preserved : without faults, the data keep the encoder's state and every ancilla has a fixed
                readout                                                            (preserved)
    sim       : 1 - missed / S0 if preserved, else 0; so 0 for the bare encoder and 1 for a
                fault-tolerant circuit                                             (fault_score)
    success   : sim == 1

Why preserved enters the sim: an ancilla with a random readout catches nothing (its readout is
1 in half of all runs, faulty or not), but missed_faults counts its X errors as caught.  With
Goto's encoder, a flag on data qubits {0,1,4} misses no fault that way.

Why the sim counts missed faults and not caught ones: caught faults can be made.  With the flag
in |0>, CX flag->0, flag->1, flag->2 leaves the state alone but adds 13 harmful faults that also
hit the flag, while all 29 missed faults of Goto's encoder stay missed.

The code between ### BEGIN SOLUTION and ### END SOLUTION is written by the students in the
notebook; RL_stab_problems/ has the same file without it.
"""

import numpy as np
import jax
import jax.numpy as jnp


# ── Score ────────────────────────────────────────────────────────────────────
def syndrome(x_data, z_data, gx_data, gz_data):
    """Syndrome of the Paulis (x_data, z_data) against the stabilizers (gx_data, gz_data).

    Bit i = 1 when the Pauli anticommutes with stabilizer i, i.e. when
    x_data . gz_data_i + z_data . gx_data_i is odd.
    x_data, z_data   : (number of Paulis, n_data) bool, on the data qubits only
    gx_data, gz_data : (number of stabilizers, n_data), on the data qubits only
    returns          : (number of Paulis, number of stabilizers) ints 0 or 1
    """
    # Cast to int first: a bool matmul gives a logical OR, not a count.
    return (x_data.astype(jnp.int32) @ gz_data.T + z_data.astype(jnp.int32) @ gx_data.T) % 2


def weight1_syndromes(gx_data, gz_data, letters="X"):
    """The syndromes of no error and of every single-qubit Pauli made of letters.

    The default "X" is the right list for |0>_L, whose Z errors are all harmless: 8 rows for
    the Steane code, no error first, then an X on each of the 7 data qubits.
    returns : (number of harmless syndromes, number of stabilizers)
    """
    n_data = gx_data.shape[1]                    # one column per data qubit
    xs_data, zs_data = [np.zeros(n_data, bool)], [np.zeros(n_data, bool)]   # no error
    for q in range(n_data):
        for a in letters:                        # the Pauli a on data qubit q
            x_data = np.zeros(n_data, bool); x_data[q] = a in "XY"
            z_data = np.zeros(n_data, bool); z_data[q] = a in "ZY"
            xs_data.append(x_data); zs_data.append(z_data)
    return syndrome(np.array(xs_data), np.array(zs_data), gx_data, gz_data)


def missed_faults(fx, fz, gx_data, gz_data):
    """True for every fault that is harmful and not caught.

    fx, fz           : (number of faults, n) X and Z bits of every fault at the end; data
                       qubits first, then ancillas
    gx_data, gz_data : (number of stabilizers, n_data) X and Z bits of the encoded state's
                       stabilizers, on the data qubits only
    returns          : (number of faults,) bool
    """
    n_data  = gx_data.shape[1]                   # one column per data qubit
    fx_data = fx[:, :n_data]                     # X part of every fault on the data qubits
    fx_anc  = fx[:, n_data:]                     # ... and on the ancillas
    # Only the X part on the data matters: Z errors never harm |0>_L of a CSS code.  So fz is dropped.
    syn = syndrome(fx_data, jnp.zeros_like(fx_data), gx_data, gz_data)
    # Harmless: the same syndrome as no error or as a single X on one data qubit.  Two X errors
    # with the same syndrome differ by a stabilizer, so they act the same on |0>_L.
    single   = weight1_syndromes(gx_data, gz_data, letters="X")
    def is_harmless(syn_f):                    # syn_f: the syndrome of one fault
        return (syn_f == single).all(-1).any() # all(-1): every bit equal; any(): for some single
    harmful = ~jax.vmap(is_harmless)(syn)      # ask that for every fault
    caught  = fx_anc.any(-1)                   # an X on an ancilla flips its readout
    return harmful & ~caught


# ── Preserved ────────────────────────────────────────────────────────────────
def preserved(tableau, start_tableau, n_data):
    """True if the fault-free circuit leaves the data in the encoder's state and every ancilla
    in a Z eigenstate (fixed readout).

    tableau       : (x, z, r) after the agent's gates, canonical
    start_tableau : (x, z, r) right after the encoder, canonical
    n_data        : number of data qubits; rows 0..n_data-1 are the data rows

    In canonical form the data rows come first and +-Z_a for each ancilla a last (their pivots
    are the last columns).  So: all bits equal those at the start, and the signs of the data
    rows too.  An ancilla sign may differ: a readout fixed at 1 instead of 0 is fine.
    """
    raise NotImplementedError("Write this function in tutorial.ipynb and pass it to the env.")


# ── The sim ──────────────────────────────────────────────────────────────────
def fault_score(tableau, start_tableau, fx, fz, gx_data, gz_data, S0):
    """The sim: 1 - missed / S0 if the fault-free circuit is preserved, else 0.

    0 for the bare encoder, 1 when no fault is missed and the state is preserved.
    tableau, start_tableau : as in preserved
    fx, fz, gx_data, gz_data : as in missed_faults
    S0 : number of missed faults of the bare encoder (FlagEnv computes it once)
    """
    raise NotImplementedError("Write this function in tutorial.ipynb and pass it to the env.")
