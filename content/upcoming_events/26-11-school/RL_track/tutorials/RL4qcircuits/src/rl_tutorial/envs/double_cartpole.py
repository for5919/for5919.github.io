"""Double inverted pendulum on a cart, written as pure JAX functions.

Two point masses m1, m2 on massless rods of lengths l1, l2, stacked on top of
each other and mounted on a cart of mass M. Angles theta1, theta2 are absolute
and measured from the upright vertical. Equations of motion from the
Lagrangian:

    Mass(q) q'' = f(q, q', F),     q = (x, theta1, theta2)

    Mass = [[M+m1+m2,        (m1+m2) l1 c1,     m2 l2 c2   ],
            [(m1+m2) l1 c1,  (m1+m2) l1^2,      m2 l1 l2 c12],
            [m2 l2 c2,       m2 l1 l2 c12,      m2 l2^2    ]]

    f = [F + (m1+m2) l1 s1 theta1'^2 + m2 l2 s2 theta2'^2,
         (m1+m2) g l1 s1 - m2 l1 l2 s12 theta2'^2,
         m2 g l2 s2 + m2 l1 l2 s12 theta1'^2]

with c_i = cos(theta_i), s_i = sin(theta_i), c12 = cos(theta1 - theta2),
s12 = sin(theta1 - theta2). Integrated with RK4.

Same interface as cartpole.py:

    obs, state = reset(key, params)
    obs, state, reward, done = step(key, state, action, params)
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class DoubleCartPoleParams(NamedTuple):
    gravity: float = 9.8
    mass_cart: float = 1.0
    m1: float = 0.1
    m2: float = 0.1
    l1: float = 0.5
    l2: float = 0.5
    force_mag: float = 10.0
    n_actions: int = 2  # forces evenly spaced in [-force_mag, force_mag]
    dt: float = 0.02
    theta_max: float = 30 * 2 * jnp.pi / 360
    x_max: float = 3
    max_steps: int = 500
    kick_std: float = 0.0
    kick_prob: float = 1.0
    init_noise: float = 0.05


class DoubleCartPoleState(NamedTuple):
    q: jax.Array  # (x, theta1, theta2)
    q_dot: jax.Array  # (x', theta1', theta2')
    t: jax.Array


OBS_DIM = 6


def get_obs(state):
    return jnp.concatenate([state.q, state.q_dot])


def reset(key, params: DoubleCartPoleParams = DoubleCartPoleParams()):
    z = jax.random.uniform(
        key, (6,), minval=-params.init_noise, maxval=params.init_noise
    )
    state = DoubleCartPoleState(z[:3], z[3:], jnp.array(0, dtype=jnp.int32))
    return get_obs(state), state


def accelerations(q, q_dot, force, p: DoubleCartPoleParams):
    _, th1, th2 = q
    _, w1, w2 = q_dot
    m12 = p.m1 + p.m2
    c1, s1, c2, s2 = jnp.cos(th1), jnp.sin(th1), jnp.cos(th2), jnp.sin(th2)
    c12, s12 = jnp.cos(th1 - th2), jnp.sin(th1 - th2)
    mass = jnp.array(
        [
            [p.mass_cart + m12, m12 * p.l1 * c1, p.m2 * p.l2 * c2],
            [m12 * p.l1 * c1, m12 * p.l1**2, p.m2 * p.l1 * p.l2 * c12],
            [p.m2 * p.l2 * c2, p.m2 * p.l1 * p.l2 * c12, p.m2 * p.l2**2],
        ]
    )
    f = jnp.array(
        [
            force + m12 * p.l1 * s1 * w1**2 + p.m2 * p.l2 * s2 * w2**2,
            m12 * p.gravity * p.l1 * s1 - p.m2 * p.l1 * p.l2 * s12 * w2**2,
            p.m2 * p.gravity * p.l2 * s2 + p.m2 * p.l1 * p.l2 * s12 * w1**2,
        ]
    )
    return jnp.linalg.solve(mass, f)


def rk4(q, q_dot, force, p):
    def deriv(y):
        return jnp.concatenate([y[3:], accelerations(y[:3], y[3:], force, p)])

    y = jnp.concatenate([q, q_dot])
    k1 = deriv(y)
    k2 = deriv(y + 0.5 * p.dt * k1)
    k3 = deriv(y + 0.5 * p.dt * k2)
    k4 = deriv(y + p.dt * k3)
    y = y + p.dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y[:3], y[3:]


def step(key, state, action, params: DoubleCartPoleParams = DoubleCartPoleParams()):
    p = params
    force = -p.force_mag + 2 * p.force_mag * action / (p.n_actions - 1)
    k_occ, k_amp = jax.random.split(key)
    force = force + jax.random.bernoulli(
        k_occ, p.kick_prob
    ) * p.kick_std * jax.random.normal(k_amp)

    q, q_dot = rk4(state.q, state.q_dot, force, p)
    new = DoubleCartPoleState(q, q_dot, state.t + 1)
    fallen = (
        (jnp.abs(q[0]) > p.x_max)
        | (jnp.abs(q[1]) > p.theta_max)
        | (jnp.abs(q[2]) > p.theta_max)
    )
    done = fallen | (new.t >= p.max_steps)
    return get_obs(new), new, jnp.array(1.0), done
