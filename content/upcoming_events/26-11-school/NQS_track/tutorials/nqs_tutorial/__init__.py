"""Helper code for the MLCQS 2026 tutorial on dynamics with neural quantum states.

Students write the TDVP code in the notebook. This package provides the parts around it:

- ``ising``     : transverse-field Ising chain (configurations, Hamiltonian, sx)
- ``exact``     : exact references (time evolution, expectation values, free-fermion <sx(t)>)
- ``sampling``  : samplers from |psi|^2 (exact, Metropolis), used in Section 7 and the bonus
- ``reference`` : reference implementations of every exercise function
- ``checks``    : ``check_<exercise>(fn)`` compares a student's function with the reference
- ``plotting``  : plotting helpers

Students who are stuck on one exercise can ``from nqs_tutorial.reference import <fn>``
and continue with the next one.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("nqs_tutorial")
except PackageNotFoundError:  # editable install without metadata, or Colab git install
    __version__ = "0.0.0"

__all__ = ["__version__"]
