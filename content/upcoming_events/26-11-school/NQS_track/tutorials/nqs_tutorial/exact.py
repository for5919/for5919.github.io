"""Exact reference: time evolution and expectation values of state vectors."""

import numpy as np
import scipy.sparse.linalg as spla


def evolve(H, psi0, times):
    """Exact states exp(-i H t) psi0 for all t in times (equally spaced, starting at 0).

    Returns an array of shape (len(times), len(psi0)).
    """
    dt = times[1] - times[0]
    psi = psi0 / np.linalg.norm(psi0)
    states = [psi]
    for _ in times[1:]:
        psi = spla.expm_multiply(-1j * dt * H, psi)
        states.append(psi)
    return np.array(states)


def expectation(op, psi):
    """<psi|op|psi> / <psi|psi> for a (sparse) matrix op and a state vector psi."""
    return np.real(np.vdot(psi, op @ psi) / np.vdot(psi, psi))


def fidelity(psi, phi):
    """|<psi|phi>|^2 / (<psi|psi> <phi|phi>)."""
    return np.abs(np.vdot(psi, phi)) ** 2 / np.real(np.vdot(psi, psi) * np.vdot(phi, phi))


def sx_free_fermions(L, J, h, times):
    """Exact <(1/L) sum_i sx_i>(t) after the quench |+...+> -> field h, for any even L (periodic chain).

    Free-fermion solution: each momentum pair (k, -k) precesses like a two-level system.
    """
    k = np.pi / L * (2 * np.arange(L) - L + 1)
    energy = 2 * np.sqrt(J**2 + h**2 - 2 * J * h * np.cos(k))
    cos_angle = 2 * (h - J * np.cos(k)) / energy
    phase = 2 * energy * np.asarray(times)[:, None]
    return np.mean(cos_angle**2 + (1 - cos_angle**2) * np.cos(phase), axis=1)
