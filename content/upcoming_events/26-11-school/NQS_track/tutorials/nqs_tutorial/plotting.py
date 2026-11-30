"""Plotting helpers for the notebook."""

import matplotlib.pyplot as plt
import numpy as np


def plot_curves(times, curves, ylabel, logy=False, ax=None, floor=1e-16, reference=None):
    """Plot several curves over time. curves maps a label to an array of values.

    Every second curve is dashed, so that curves on top of each other stay visible.
    reference (optional) is drawn first as a thick black line labeled "exact", so that the curves lie on top of it.
    With logy=True, values below floor (e.g. rounding errors around zero) are drawn at floor.
    A first value below 1e-12 is not drawn (the infidelity is zero at t = 0, which would stretch the axis).
    The legend is placed below the axes, where it cannot cover the curves.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    if reference is not None:
        ax.plot(times[: len(reference)], reference, "k-", linewidth=4.5, label="exact")
    for n, (label, values) in enumerate(curves.items()):
        values = np.array(np.real(values), dtype=float)
        if logy:
            first_is_zero = values[0] < 1e-12
            values = np.maximum(values, floor)
            if first_is_zero:
                values[0] = np.nan
        ax.plot(times[: len(values)], values, label=label, linewidth=2.8, linestyle="-" if n % 2 == 0 else "--")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("time $tJ$")
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=9, handlelength=2.6)
    return ax


def plot_spectrum(times, eigenvalues, title="", ax=None, floor=1e-16):
    """Scatter all eigenvalues of S at each time step. Values below floor are drawn at floor."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    eigenvalues = np.maximum(np.asarray(eigenvalues), floor)
    times = np.repeat(np.asarray(times)[: len(eigenvalues)], eigenvalues.shape[1])
    ax.scatter(times, eigenvalues.ravel(), s=1, color="k", alpha=0.3)
    ax.set_yscale("log")
    ax.set_xlabel("time $tJ$")
    ax.set_ylabel("eigenvalues of $S$")
    ax.set_title(title)
    return ax
