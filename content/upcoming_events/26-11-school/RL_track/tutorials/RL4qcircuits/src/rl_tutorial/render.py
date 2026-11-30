"""Animations of the (double) cart-pole and Bloch-sphere plots for Jupyter notebooks."""

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def animate_cartpole(obs, actions=None, double=False, pole_lengths=(1.0, 1.0), dt=0.02,
                     x_max=3.0, skip=2, n_actions=2):
    """obs: (T, obs_dim) array from record_episode.

    single pole: obs = (x, x_dot, theta, theta_dot)
    double pole: obs = (x, theta1, theta2, x_dot, theta1_dot, theta2_dot)
    pole_lengths: drawn lengths (full pole length = 2 * half_length for the single pole).
    """
    obs = np.asarray(obs)[::skip]
    if actions is not None:
        actions = np.asarray(actions)[::skip]
    x = obs[:, 0]
    thetas = [obs[:, 1], obs[:, 2]] if double else [obs[:, 2]]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.set_xlim(-x_max - 0.5, x_max + 0.5)
    ax.set_ylim(-0.3, sum(pole_lengths[: len(thetas)]) + 0.3)
    ax.set_aspect("equal")
    ax.axhline(0, color="k", lw=1)
    for b in (-x_max, x_max):
        ax.axvline(b, color="gray", ls=":", lw=1)
    cart = plt.Rectangle((0, -0.1), 0.4, 0.2, color="#444444")
    ax.add_patch(cart)
    (poles,) = ax.plot([], [], "-o", lw=3, color="#00798c", ms=6)
    arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#d1495b"))
    title = ax.set_title("")
    plt.close(fig)

    def frame(i):
        cart.set_x(x[i] - 0.2)
        px, py = [x[i]], [0.0]
        for th, length in zip(thetas, pole_lengths):
            px.append(px[-1] + length * np.sin(th[i]))
            py.append(py[-1] + length * np.cos(th[i]))
        poles.set_data(px, py)
        if actions is not None:
            push = -1 + 2 * actions[i] / (n_actions - 1)
            arrow.set_position((x[i], -0.2))
            arrow.xy = (x[i] + 0.5 * push, -0.2)
        title.set_text(f"t = {i * skip * dt:5.2f} s")
        return cart, poles, arrow, title

    anim = animation.FuncAnimation(fig, frame, frames=len(x), interval=1000 * dt * skip, blit=True)
    return HTML(anim.to_jshtml())


# Bloch sphere in the style of qiskit's plot_bloch_vector (itself based on QuTiP's Bloch class),
# drawn with plain matplotlib: no need to install qiskit.
BLOCH_COLORS = ["#dc267f", "#648fff", "#fe6100", "#785ef0", "#ffb000"]  # qiskit's palette


class _Arrow3D(FancyArrowPatch):
    """An arrow between two points in a 3D axis."""

    def __init__(self, start, end, **kwargs):
        super().__init__((0, 0), (0, 0), **kwargs)
        self._verts3d = np.stack([start, end]).T

    def do_3d_projection(self, renderer=None):
        xs, ys, zs = proj3d.proj_transform(*self._verts3d, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)


def _bloch_arrow(ax, vec, color, lw=3):
    ax.add_artist(_Arrow3D(np.zeros(3), np.asarray(vec, dtype=float), mutation_scale=18, lw=lw,
                           arrowstyle="-|>", color=color))


def _draw_sphere(ax):
    frame = dict(color="gray", lw=1, alpha=0.4)
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    x, y, z = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)
    ax.plot_surface(x, y, z, color="#FFDDDD", alpha=0.15, linewidth=0, shade=False, zorder=0)
    ax.plot_wireframe(x, y, z, rstride=5, cstride=5, color="gray", alpha=0.2, lw=0.8)
    t = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(t), np.sin(t), 0 * t, **frame)  # equator
    ax.plot(np.cos(t), 0 * t, np.sin(t), **frame)  # x-z circle
    ax.plot(0 * t, np.cos(t), np.sin(t), **frame)  # y-z circle
    for a in np.eye(3):
        ax.plot(*np.stack([-a, a]).T, **frame)
    labels = dict(fontsize=16, ha="center", va="center")
    ax.text(1.35, 0, 0, "$x$", **labels)
    ax.text(0, 1.3, -0.12, "$y$", **labels)
    ax.text(0, 0, 1.22, r"$|0\rangle$", **labels)
    ax.text(0, 0, -1.25, r"$|1\rangle$", **labels)


def _arc(p0, p1, n_points=10):
    """Points on the sphere from p0 to p1.

    Our gates are rotations about x, y or z, which keep the component along their axis fixed: if one axis does (up to
    rounding), we draw the arc of that rotation. Otherwise (e.g. noise) the shortest arc (great circle).
    """
    p0, p1 = p0 / np.linalg.norm(p0), p1 / np.linalg.norm(p1)
    ts = np.linspace(0, 1, n_points)[:, None]
    i = int(np.argmin(np.abs(p0 - p1)))  # the axis whose component changes least
    n = np.eye(3)[i]
    u0, u1 = p0 - p0[i] * n, p1 - p1[i] * n
    if abs(p0[i] - p1[i]) < 1e-3 and np.linalg.norm(u0) > 1e-3 and np.linalg.norm(u1) > 1e-3:
        angle = np.arctan2(n @ np.cross(u0, u1), u0 @ u1) * ts
        return p0 * np.cos(angle) + np.cross(n, p0) * np.sin(angle) + n * p0[i] * (1 - np.cos(angle))
    omega = np.arccos(np.clip(p0 @ p1, -1.0, 1.0))
    if omega < 1e-6:
        return np.stack([p0, p1])
    return (np.sin((1 - ts) * omega) * p0 + np.sin(ts * omega) * p1) / np.sin(omega)


def _bloch_fidelity(vec, target):
    """Fidelity between two pure states from their Bloch vectors: (1 + n . n_target) / 2."""
    return (1 + np.asarray(vec) @ np.asarray(target)) / 2


TARGET_COLOR = BLOCH_COLORS[0]  # magenta
TIME_CMAP = LinearSegmentedColormap.from_list("time", plt.cm.Blues(np.linspace(0.45, 1.0, 256)))  # light = early


def _setup_axis(ax, title, elev, azim, target):
    if target is not None:
        _bloch_arrow(ax, target, TARGET_COLOR)
        ax.legend(handles=[Line2D([], [], color=TARGET_COLOR, lw=3, label="target")], loc="upper left",
                  fontsize=9, frameon=False)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_zlim(-1.1, 1.1)
    ax.set_axis_off()
    ax.set_title(title)


def _time_colors(points, times, T, elev, azim):
    """Time gradient (light = early, dark = late), faded where the point is on the far side of the sphere."""
    e, a = np.radians(elev), np.radians(azim)
    to_viewer = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    c = TIME_CMAP(np.asarray(times) / max(T, 1))
    c[:, 3] = np.where(np.asarray(points) @ to_viewer < 0, 0.45, 1.0)
    return c


def _gradient_segments(path, elev, azim, n_points=10):
    """The arcs of all steps, cut into short segments, and the color of every segment."""
    T = len(path) - 1
    segments, mids, times = [], [], []
    for i in range(T):
        arc = _arc(path[i], path[i + 1], n_points)
        t = i + np.linspace(0, 1, len(arc))
        segments.append(np.stack([arc[:-1], arc[1:]], axis=1))
        mids.append((arc[1:] + arc[:-1]) / 2)
        times.append((t[1:] + t[:-1]) / 2)
    if T == 0:
        return np.zeros((0, 2, 3)), np.zeros((0, 4))
    segments, mids, times = np.concatenate(segments), np.concatenate(mids), np.concatenate(times)
    return segments, _time_colors(mids, times, T, elev, azim)


def plot_bloch(path, target=None, ax=None, title="", elev=30, azim=30):
    """Draw one trajectory on the Bloch sphere.

    path: (T + 1, 3) Bloch vectors, from the initial state to the final one. Every step is drawn as the arc of its
    gate, and time is color-coded: light blue at the start, dark blue at the end. Parts of the path on the far side
    of the sphere are faded. target: Bloch vector (3,), drawn as a magenta arrow.
    elev, azim: viewing angles in degrees (qiskit uses elev=30, azim=-60). Avoid looking along an axis
    (e.g. azim=0): circles about the other axes are then seen edge-on and look like straight lines.
    """
    if ax is None:
        ax = plt.figure(figsize=(4.5, 4.5)).add_subplot(projection="3d")
    _draw_sphere(ax)
    path = np.asarray(path, dtype=float)
    T = len(path) - 1
    segments, seg_colors = _gradient_segments(path, elev, azim)
    ax.add_collection3d(Line3DCollection(segments, colors=seg_colors, lw=2.5))
    ax.scatter(*path.T, color=_time_colors(path, np.arange(T + 1), T, elev, azim), s=18, depthshade=False)
    _setup_axis(ax, title, elev, azim, target)
    return ax


def animate_bloch(path, target=None, actions=None, action_names=None, title="", frames_per_step=6, interval=80,
                  elev=30, azim=30):
    """Animate one protocol on the Bloch sphere, gate by gate.

    path: (T + 1, 3) Bloch vectors, from the initial state to the final one; actions: the T actions (optional),
    shown with their names action_names. Same colors as plot_bloch: light blue at the start, dark blue at the end.
    Returns an HTML animation for Jupyter.
    """
    path = np.asarray(path, dtype=float)
    T = len(path) - 1
    frames = [(0, path[0], 0.0)]  # (step, Bloch vector, time) for every frame
    for i in range(T):
        arc = _arc(path[i], path[i + 1], frames_per_step + 1)
        frames += [(i + 1, p, i + j / (len(arc) - 1)) for j, p in enumerate(arc) if j > 0]
    frames += [frames[-1]] * 10  # pause at the end
    segments, seg_colors = _gradient_segments(path, elev, azim, frames_per_step + 1)
    dot_colors = _time_colors(path, np.arange(T + 1), T, elev, azim)

    fig = plt.figure(figsize=(4.5, 4.5), dpi=80)
    ax = fig.add_subplot(projection="3d")
    _draw_sphere(ax)
    _setup_axis(ax, title, elev, azim, target)
    trace = Line3DCollection([], lw=2.5)
    ax.add_collection3d(trace, autolim=False)
    dots = ax.scatter([], [], [], s=18, depthshade=False)
    state = _Arrow3D(np.zeros(3), path[0], mutation_scale=18, lw=3, arrowstyle="-|>", color=TIME_CMAP(0.0))
    ax.add_artist(state)
    label = ax.text2D(0.5, 0.02, "", transform=ax.transAxes, ha="center", fontsize=11)
    plt.close(fig)

    def frame(k):
        step, p, time = frames[k]
        n = int(round(time * frames_per_step))  # number of segments drawn so far
        trace.set_segments(segments[:n])
        trace.set_color(seg_colors[:n])
        dots._offsets3d = tuple(path[: step + 1].T)
        dots.set_color(dot_colors[: step + 1])
        state._verts3d = np.stack([np.zeros(3), p]).T
        state.set_color(TIME_CMAP(time / max(T, 1)))
        text = f"step {step}"
        if actions is not None and step > 0:
            a = int(actions[step - 1])
            text += f"   gate: {action_names[a] if action_names is not None else a}"
        if target is not None:
            text += f"   F = {_bloch_fidelity(p, target):.3f}"
        label.set_text(text)
        return trace, dots, state, label

    anim = animation.FuncAnimation(fig, frame, frames=len(frames), interval=interval, blit=False)
    return HTML(anim.to_jshtml())
