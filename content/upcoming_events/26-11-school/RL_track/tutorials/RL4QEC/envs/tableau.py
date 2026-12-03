"""Stabilizer-tableau simulator (JAX).

A stabilizer state on n qubits is stored as n stabilizer generators, each a signed
Pauli string, packed into three arrays

    x : (n, n) bool   x[i, q] = 1  -> generator i has an X or Y on qubit q
    z : (n, n) bool   z[i, q] = 1  -> generator i has a Z or Y on qubit q
    r : (n,)   bool   r[i]    = 1  -> generator i carries a MINUS sign

Clifford gates act linearly on (x, z), and all the phase bookkeeping collapses into
the sign bit r (Aaronson & Gottesman, quant-ph/0406196).  Every function here is
pure: it returns a new tableau and never changes its input.
"""

import numpy as np
import jax
import jax.numpy as jnp


# ── States and gates ─────────────────────────────────────────────────────────
def zero_state_tableau(n):
    """
    Stabilizer tableau for |0>^n. Row q: +Z_q.
    """
    x = jnp.zeros((n, n), dtype=jnp.bool_)   # no X anywhere
    z = jnp.eye(n, dtype=jnp.bool_)          # generator q has Z on qubit q
    r = jnp.zeros(n, dtype=jnp.bool_)        # all signs +
    return x, z, r


def apply_h(tableau, q):
    """
    H on qubit q: X->Z, Z->X, sign ^= x&z.
    """
    x, z, r = tableau
    xq, zq = x[:, q], z[:, q]
    r = jnp.logical_xor(r, xq & zq)
    x = x.at[:, q].set(zq)
    z = z.at[:, q].set(xq)
    return x, z, r


def apply_s(tableau, q):
    """
    S on qubit q: X->Y, Z->Z, sign ^= x&z.
    """
    x, z, r = tableau
    xq, zq = x[:, q], z[:, q]
    r = jnp.logical_xor(r, xq & zq)
    z = z.at[:, q].set(jnp.logical_xor(zq, xq))
    return x, z, r


def apply_cnot(tableau, control, target):
    """
    CNOT(control, target).
    """
    x, z, r = tableau
    xc, xt = x[:, control], x[:, target]
    zc, zt = z[:, control], z[:, target]
    phase_flip = xc & zt & jnp.logical_xor(jnp.logical_xor(xt, zc), jnp.bool_(True))
    r = jnp.logical_xor(r, phase_flip)
    x = x.at[:, target].set(jnp.logical_xor(xt, xc))
    z = z.at[:, control].set(jnp.logical_xor(zc, zt))
    return x, z, r


GATE_NAMES = ("H", "S", "CX")   # gate_id 0, 1, 2


def apply_gate(tableau, gate_id, q1, q2):
    """
    Apply gate `gate_id` (see GATE_NAMES) on qubit q1; CX also uses q2 as its target.
    lax.switch picks the branch, so this also works under jit with a traced gate_id.
    """
    return jax.lax.switch(gate_id, [
        lambda t: apply_h(t, q1),
        lambda t: apply_s(t, q1),
        lambda t: apply_cnot(t, q1, q2),
    ], tableau)


# ── Canonical form ───────────────────────────────────────────────────────────
def canonicalize(tableau):
    """
    Row-reduce the tableau to fully reduced row echelon form over the columns
    X_0..X_{n-1}, Z_0..Z_{n-1}, carrying the signs along.

    A state has many generating sets (any product of generators is another
    generator), but only one canonical form, bits and signs.  So two tableaus
    describe the same state exactly when their canonical forms are equal.
    """
    x, z, r = tableau
    N = x.shape[0]
    M = jnp.concatenate([x, z], axis=1).astype(jnp.int32)
    r = r.astype(jnp.int32)
    rows = jnp.arange(N)

    def body_row(carry, row):
        M, r, pivot_col = carry
        active_rows = (rows >= row)
        col_has_one  = jnp.any(M & active_rows[:, None], axis=0)
        col_valid    = col_has_one & (jnp.arange(2 * N) >= pivot_col)
        pivot_col    = jnp.argmax(col_valid)
        valid        = (M[:, pivot_col] == 1) & active_rows

        # Move the pivot row p (first active row with a 1 in pivot_col; row itself if
        # there is none) to position row, by swapping rows row and p.
        p    = jnp.where(jnp.any(valid), jnp.argmax(valid), row)
        perm = rows.at[row].set(p).at[p].set(row)
        M, r = M[perm], r[perm]

        pivot_vec = M[row]
        pivot_r   = r[row]
        elim_mask = (M[:, pivot_col] == 1) & (rows != row)
        xi_all = M[:, :N];  zi_all = M[:, N:]
        xp = pivot_vec[:N]; zp = pivot_vec[N:]

        # Aaronson-Gottesman g function: phase contribution per qubit when
        # multiplying the eliminated row by the pivot row.
        g_all = (xp*(1-zp)*zi_all*(2*xi_all - 1)
               + (1-xp)*zp*xi_all*(1 - 2*zi_all)
               + xp*zp*(zi_all - xi_all))
        phase_sum = (2*r + 2*pivot_r + jnp.sum(g_all, axis=1)) % 4
        r_new_all = jnp.where(phase_sum != 0, 1, 0)

        M = jnp.where(elim_mask[:, None], M ^ pivot_vec[None, :], M)
        r = jnp.where(elim_mask, r_new_all, r)
        return (M, r, pivot_col + 1), None

    (M, r, _), _ = jax.lax.scan(body_row, (M, r, 0), rows)
    return M[:, :N].astype(jnp.bool_), M[:, N:].astype(jnp.bool_), r.astype(jnp.bool_)


def flatten_tableau(tableau):
    """
    Flatten (x, z, r) to 1-D int32 array of length 2n^2 + n.
    Ordering: for each row i, x[i,0], ..., x[i,n-1], then z[i,0], ..., z[i,n-1];
    then all r bits.
    """
    x, z, r = tableau
    xz = jnp.concatenate([x, z], axis=1)
    return jnp.concatenate([xz.reshape(-1), r]).astype(jnp.int32)


# ── Pauli strings ────────────────────────────────────────────────────────────
PAULI_BITS = {"I": (0, 0), "X": (1, 0), "Z": (0, 1), "Y": (1, 1)}   # letter -> (x bit, z bit)


def parse_target(target_strings):
    """
    Parse stabilizer strings (e.g. '+XXXX', '+ZZII') into (x, z, r) arrays.
    Supports I, X, Z, Y.  A string is the sign times the tensor product of its letters,
    Y included (Y is the Hermitian Pauli, no extra i): '+YY' is +Y(x)Y, and the Bell pair
    {+XX, +ZZ} is equally {+XX, -YY}.  The Aaronson-Gottesman tableau uses the same
    convention (x = z = 1 with sign r means (-1)^r Y), so no correction is applied for any
    number of Y letters.
    """
    x_rows, z_rows, r_signs = [], [], []
    for stab in target_strings:
        s = stab.strip().upper()
        if s[0] in "+-":
            sign, s = s[0], s[1:]
        else:
            sign = "+"
        r_signs.append(sign == "-")
        x_rows.append([PAULI_BITS[c][0] for c in s])   # KeyError on any letter but I, X, Y, Z
        z_rows.append([PAULI_BITS[c][1] for c in s])
    return (
        jnp.array(x_rows, dtype=jnp.bool_),
        jnp.array(z_rows, dtype=jnp.bool_),
        jnp.array(r_signs, dtype=jnp.bool_),
    )


def tableau_to_stabilizer_strings(tableau):
    """
    Convert a stabilizer tableau into a list of signed Pauli strings (inverse of parse_target).
    """
    x, z, r = (np.asarray(a) for a in tableau)
    letters = np.array(["I", "X", "Z", "Y"])[x.astype(int) + 2 * z.astype(int)]
    return [("-" if r[i] else "+") + "".join(letters[i]) for i in range(x.shape[0])]
