"""Minimal multilayer perceptron in plain JAX (parameters are a list of (W, b))."""

import jax
import jax.numpy as jnp


def init_mlp(key, sizes, scale_last=1.0):
    """sizes = [in, hidden, ..., out]. Orthogonal-ish (scaled normal) init."""
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for i, (k, n_in, n_out) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        scale = jnp.sqrt(1.0 / n_in)
        if i == len(sizes) - 2:
            scale = scale * scale_last
        W = scale * jax.random.normal(k, (n_in, n_out))
        b = jnp.zeros(n_out)
        params.append((W, b))
    return params


def mlp(params, x):
    for W, b in params[:-1]:
        x = jnp.tanh(x @ W + b)
    W, b = params[-1]
    return x @ W + b
