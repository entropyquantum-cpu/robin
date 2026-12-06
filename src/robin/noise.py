"""Which kinds of noise does the compass tolerate?

The radical-pair compass signal is the difference in singlet yield between
field directions.  Real spins (and real qubits) are noisy.  This module
generalises the electron-relaxation model of robin.model to a small menu of
Markovian noise channels, each acting on the spins of the pair:

  electron_relax   isotropic random fields on each electron: Bloch vector
                   decays as exp(-r t) (T1 = T2 = 1/r)
  electron_dephase random z fields on each electron: only the transverse
                   Bloch components decay, as exp(-r t) (pure T2)
  electron_flip    random x/y fields on each electron (T1-like, no pure dephasing):
                   z component decays as exp(-r t), transverse as exp(-r t / 2)
  nuclear_depol    isotropic random fields on every nucleus, Bloch decay exp(-r t)

plus a time-independent depolarisation of the measured electron pair,
P_S -> f P_S + (1 - f) / 4, which is what a fixed-depth circuit (the
"exact" method) mostly does on a chip.  Because the quadrature weights sum
to ~1, that channel scales the contrast by exactly f and cannot change its sign.

All rates are in units of the electron Larmor frequency (omega = 1).

Note on the circuits: the ancilla qubit that purifies each nucleus is never
measured, so noise acting only on the ancilla is invisible in P_S.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np

from .model import SPIN, RadicalPair

CHANNELS = ("electron_relax", "electron_dephase", "electron_flip", "nuclear_depol")


@dataclass(frozen=True)
class Noise:
    """Rates of each channel (units of omega). All zero = the closed system."""

    electron_relax: float = 0.0
    electron_dephase: float = 0.0
    electron_flip: float = 0.0
    nuclear_depol: float = 0.0

    def __post_init__(self):
        for k, v in asdict(self).items():
            if v < 0:
                raise ValueError("rate {} must be >= 0".format(k))

    @staticmethod
    def single(channel: str, rate: float) -> "Noise":
        if channel not in CHANNELS:
            raise ValueError("unknown channel {!r}; choose from {}".format(channel, CHANNELS))
        return Noise(**{channel: rate})

    def pauli_rates(self, site_kind: str) -> tuple[float, float, float]:
        """Dissipator rates (gx, gy, gz) for one spin of the given kind ('electron' or 'nucleus').

        A Pauli dissipator with rate g damps the two orthogonal Bloch
        components at 2g.  Isotropic rate r -> g = r/4 each; pure dephasing
        r -> gz = r/2; flips r -> gx = gy = r/4.
        """
        if site_kind == "electron":
            gi = self.electron_relax / 4
            return (gi + self.electron_flip / 4, gi + self.electron_flip / 4, gi + self.electron_dephase / 2)
        if site_kind == "nucleus":
            g = self.nuclear_depol / 4
            return (g, g, g)
        raise ValueError(site_kind)


def noisy_liouvillian(pair: RadicalPair, theta: float, noise: Noise, phi: float = 0.0) -> np.ndarray:
    """Liouville-space generator (column-stacking vec) of the pair under noise."""
    H = pair.hamiltonian(theta, phi)
    d = pair.dim
    Id = np.eye(d)
    L = -1j * (np.kron(Id, H) - np.kron(H.T, Id))
    sites = [(0, "electron"), (1, "electron")] + [(2 + j, "nucleus") for j in range(pair.n_nuclei)]
    for site, kind in sites:
        for g, S in zip(noise.pauli_rates(kind), SPIN):
            if g > 0:
                P = pair._op(2 * S, site)
                L += g * (np.kron(P.conj(), P) - np.kron(Id, Id))
    return L


def noisy_singlet_yield(pair: RadicalPair, theta: float, noise: Noise, phi: float = 0.0,
                        k: float | None = None, f: float = 1.0) -> float:
    """Phi_S = k Tr[P_S (k - L)^-1 rho0], then readout-side depolarisation f."""
    k = pair.k if k is None else k
    L = noisy_liouvillian(pair, theta, noise, phi)
    rho0 = pair.initial_state().reshape(-1, order="F")
    ps = pair.singlet_projector().reshape(-1, order="F")
    x = np.linalg.solve(k * np.eye(L.shape[0]) - L, rho0)
    y = float(np.real(k * np.vdot(ps, x)))
    return f * y + (1 - f) / 4


def noisy_singlet_probability(pair: RadicalPair, theta: float, times, noise: Noise, phi: float = 0.0,
                              f: float = 1.0) -> np.ndarray:
    """P_S(t) under noise (one eigendecomposition for all times), then depolarisation f."""
    L = noisy_liouvillian(pair, theta, noise, phi)
    rho0 = pair.initial_state().reshape(-1, order="F")
    psv = pair.singlet_projector().reshape(-1, order="F")
    lam, R = np.linalg.eig(L)
    c = np.linalg.solve(R, rho0)
    left = psv.conj() @ R
    ts = np.atleast_1d(np.asarray(times, dtype=float))
    vals = np.real(((left * c)[None, :] * np.exp(np.outer(ts, lam))).sum(axis=1))
    return f * vals + (1 - f) / 4


def contrast(pair: RadicalPair, noise: Noise = Noise(), thetas: Sequence[float] = (0.0, np.pi / 2),
             f: float = 1.0) -> float:
    """Compass contrast Phi_S(thetas[0]) - Phi_S(thetas[-1]) under noise."""
    return noisy_singlet_yield(pair, thetas[0], noise, f=f) - noisy_singlet_yield(pair, thetas[-1], noise, f=f)


def tolerance_curve(pair: RadicalPair, channel: str, rates: Sequence[float],
                    thetas: Sequence[float] = (0.0, np.pi / 2)) -> np.ndarray:
    """Contrast relative to the noiseless contrast, for each rate of one channel."""
    c0 = contrast(pair, Noise(), thetas)
    if abs(c0) < 1e-12:
        raise ValueError("noiseless contrast is zero; nothing to tolerate")
    return np.array([contrast(pair, Noise.single(channel, r), thetas) / c0 for r in rates])


def half_contrast_rate(pair: RadicalPair, channel: str, thetas: Sequence[float] = (0.0, np.pi / 2),
                       r_max: float = 100.0) -> float:
    """Smallest rate of one channel at which the contrast falls to half its noiseless value.

    Returns inf if the contrast never falls to half below r_max (the channel
    is tolerated), found by a log grid then bisection on the first crossing.
    """
    rates = np.geomspace(1e-4, r_max, 61)
    rel = tolerance_curve(pair, channel, rates, thetas)
    below = np.nonzero(rel <= 0.5)[0]
    if len(below) == 0:
        return float("inf")
    i = below[0]
    if i == 0:
        return float(rates[0])
    lo, hi = rates[i - 1], rates[i]
    c0 = contrast(pair, Noise(), thetas)
    for _ in range(50):
        mid = np.sqrt(lo * hi)
        if contrast(pair, Noise.single(channel, mid), thetas) / c0 > 0.5:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def fit_noise(pair: RadicalPair, thetas: Sequence[float], times: Sequence[float], ps: Sequence[float],
              channels: Sequence[str] = ("electron_relax", "nuclear_depol"), fit_f: bool = True) -> dict:
    """Least-squares fit of channel rates (and optionally f) to measured P_S values.

    ps is ordered theta-major (all times for thetas[0], then thetas[1], ...),
    like CompassExperiment.  Rates are fitted in log space (>= 0).  Returns
    the rates, f, rms residual and the yields/contrast the fitted model implies.
    """
    from scipy.optimize import least_squares

    ps = np.asarray(ps, dtype=float)
    channels = list(channels)

    def unpack(x):
        rates = {c: float(np.exp(v)) for c, v in zip(channels, x[:len(channels)])}
        f = float(x[-1]) if fit_f else 1.0
        return Noise(**rates), f

    def resid(x):
        noise, f = unpack(x)
        m = np.concatenate([noisy_singlet_probability(pair, th, times, noise, f=f) for th in thetas])
        return m - ps

    x0 = [np.log(1e-2)] * len(channels) + ([0.97] if fit_f else [])
    lb = [np.log(1e-6)] * len(channels) + ([0.2] if fit_f else [])
    ub = [np.log(10.0)] * len(channels) + ([1.0] if fit_f else [])
    sol = least_squares(resid, x0, bounds=(lb, ub))
    noise, f = unpack(sol.x)
    ys = [noisy_singlet_yield(pair, th, noise, f=f) for th in thetas]
    return {"rates": {c: getattr(noise, c) for c in channels}, "f": f,
            "rms": float(np.sqrt(np.mean(sol.fun ** 2))), "model_yields": ys,
            "model_contrast": float(ys[0] - ys[-1])}
