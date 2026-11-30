"""Cart-pole (inverted pendulum on a cart) (written in JAX).

This is inspired by the classic Barto, Sutton & Anderson (1983) benchmark. On
top of that we add one knob: a random force ``kick_std * xi``, ``xi ~ N(0, 1)``,
acting on the cart with probability ``kick_prob`` at every step. With ``kick_std
= 0`` this is the textbook problem.

Interface (shared by every environment in this tutorial):

    obs, state = reset(key, params)
    obs, state, reward, done = step(key, state, action, params)

All functions are pure, so they can be ``jax.jit``-ed and ``jax.vmap``-ed.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp


class CartPoleParams(NamedTuple):
    gravity: float = 9.8
    mass_cart: float = 1.0
    mass_pole: float = 0.1
    half_length: float = 0.5  # half of the pole length
    force_mag: float = 10.0  # |F| applied by the agent (N)
    dt: float = 0.02  # integration time step (s)
    theta_max: float = 30 * 2 * jnp.pi / 360  # pole falls beyond +-30 deg
    x_max: float = 3.0  # cart leaves the track beyond +-3 m
    max_steps: int = 500  # episode length cap
    kick_std: float = 0.0  # std of the random force on the cart (N)
    kick_prob: float = 1.0  # probability per step that a kick happens


class CartPoleState(NamedTuple):
    x: jax.Array
    x_dot: jax.Array
    theta: jax.Array
    theta_dot: jax.Array
    t: jax.Array


N_ACTIONS = 2  # 0: push left, 1: push right
OBS_DIM = 4  # (x, x_dot, theta, theta_dot)


def get_obs(state: CartPoleState) -> jax.Array:
    return jnp.stack([state.x, state.x_dot, state.theta, state.theta_dot])


def reset(key: jax.Array, params: CartPoleParams = CartPoleParams()):
    x, x_dot, theta, theta_dot = jax.random.uniform(
        key, (4,), minval=-0.05, maxval=0.05
    )
    state = CartPoleState(x, x_dot, theta, theta_dot, jnp.array(0, dtype=jnp.int32))
    return get_obs(state), state


def step(
    key: jax.Array,
    state: CartPoleState,
    action: jax.Array,
    params: CartPoleParams = CartPoleParams(),
):
    p = params
    force = jnp.where(action == 1, p.force_mag, -p.force_mag)
    k_occ, k_amp = jax.random.split(key)  # occurrence and amplitude
    kick = (
        jax.random.bernoulli(k_occ, p.kick_prob) * p.kick_std * jax.random.normal(k_amp)
    )
    force = force + kick

    total_mass = p.mass_cart + p.mass_pole
    pml = p.mass_pole * p.half_length
    cos, sin = jnp.cos(state.theta), jnp.sin(state.theta)

    temp = (force + pml * state.theta_dot**2 * sin) / total_mass
    theta_acc = (p.gravity * sin - cos * temp) / (
        p.half_length * (4.0 / 3.0 - p.mass_pole * cos**2 / total_mass)
    )
    x_acc = temp - pml * theta_acc * cos / total_mass

    # explicit Euler integration
    new = CartPoleState(
        x=state.x + p.dt * state.x_dot,
        x_dot=state.x_dot + p.dt * x_acc,
        theta=state.theta + p.dt * state.theta_dot,
        theta_dot=state.theta_dot + p.dt * theta_acc,
        t=state.t + 1,
    )

    fallen = (jnp.abs(new.x) > p.x_max) | (jnp.abs(new.theta) > p.theta_max)
    done = fallen | (new.t >= p.max_steps)
    reward = jnp.array(1.0)  # +1 for every step the pole stays up
    return get_obs(new), new, reward, done
