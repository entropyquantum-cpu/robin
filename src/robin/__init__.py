"""robin: radical-pair magnetoreception on qubits.

The radical-pair mechanism is the leading physical model for how migratory
birds sense the direction of the Earth's magnetic field: a light-made pair of
electron spins starts in a singlet state, precesses under the weak geomagnetic
field and the anisotropic hyperfine field of nearby nuclei, and recombines with
a rate that depends on whether it is still singlet.  The singlet yield then
depends on the angle between the field and the molecule.

This package provides
- :mod:`robin.model`   exact classical reference (Hamiltonian, singlet
  probability P_S(t), singlet yield, compass anisotropy),
- :mod:`robin.circuits` quantum circuits whose measured bits give P_S(t),
- :mod:`robin.analysis` turning measured counts into P_S, yields and errors,
- :mod:`robin.noise`     which noise channels the compass signal tolerates.
"""
from .model import (
    RadicalPair,
    Nucleus,
    field_direction,
    singlet_probability,
    singlet_yield,
    anisotropy,
    liouvillian,
    singlet_probability_relaxed,
    singlet_yield_relaxed,
)
from .noise import Noise, contrast, half_contrast_rate, tolerance_curve, fit_noise

__version__ = "0.1.0.dev0"

__all__ = [
    "RadicalPair",
    "Nucleus",
    "field_direction",
    "singlet_probability",
    "singlet_yield",
    "anisotropy",
    "liouvillian",
    "singlet_probability_relaxed",
    "singlet_yield_relaxed",
    "Noise",
    "contrast",
    "half_contrast_rate",
    "tolerance_curve",
    "fit_noise",
    "__version__",
]
