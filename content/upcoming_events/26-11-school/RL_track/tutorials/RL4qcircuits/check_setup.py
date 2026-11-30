"""Run this once after installing:  python check_setup.py

It checks the Python version and the packages, then trains a small agent on
CartPole (few seconds). If it ends with "READY", you are all set.
"""

import sys
import time

MIN_PY = (3, 10)


def fail(msg):
    print(f"\n❌ {msg}\n   See the 'Troubleshooting' section of README.md.")
    sys.exit(1)


print(f"Python {sys.version.split()[0]} at {sys.executable}")
if sys.version_info < MIN_PY:
    fail(f"Python >= {MIN_PY[0]}.{MIN_PY[1]} is required.")

try:
    import jax
    import matplotlib
    import numpy as np
    import optax
except ImportError as e:
    fail(
        f"Missing package: {e.name}. Did you activate the environment and run "
        "'pip install -r requirements.txt'?"
    )

try:
    from rl_tutorial import reinforce
    from rl_tutorial.envs import cartpole
except ImportError:
    fail(
        "The tutorial package 'rl_tutorial' is not installed. Run "
        "'pip install -e .' from the repository folder."
    )

print(
    f"jax {jax.__version__} | optax {optax.__version__} | numpy {np.__version__} "
    f"| matplotlib {matplotlib.__version__}"
)
print(f"devices: {jax.devices()}")

try:
    import jupyterlab  # noqa: F401
except ImportError:
    print("⚠️  jupyterlab not found: you will need some way to open .ipynb notebooks.")

print("\nTraining a small agent (be patient)...")
cfg = reinforce.ReinforceConfig()
env_params = cartpole.CartPoleParams()
key = jax.random.key(0)
key, k_init = jax.random.split(key)
params, opt, opt_state = reinforce.init(
    k_init, cartpole.OBS_DIM, cartpole.N_ACTIONS, cfg
)
train_step = reinforce.make_train_step(cartpole, env_params, cfg, opt)

t0 = time.time()
n_iters = 150
for it in range(n_iters):
    key, k = jax.random.split(key)
    params, opt_state, metrics = train_step(params, opt_state, k)
    if it % 30 == 0 or it == n_iters - 1:
        print(
            f"  iteration {it:4d}   average episode length {float(metrics['episode_return']):6.1f} / 500"
        )
elapsed = time.time() - t0

final = float(metrics["episode_return"])
print(f"\nTraining took {elapsed:.1f} s.")
if final < 300:
    fail(
        f"The agent did not learn as expected (final length {final:.0f}). "
        "Please report this, with the output above, to the tutor."
    )
if elapsed > 60:
    print(
        "⚠️  Your machine is slow (you have a potato pc); training runs in the tutorial may take a few minutes."
    )

print("\n✅ READY: see you at the tutorial!")
