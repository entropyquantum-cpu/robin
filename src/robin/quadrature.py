"""Singlet yield from a handful of time samples.

The yield is Phi_S = int_0^inf k exp(-k t) P_S(t) dt.  Each frequency w in
P_S(t) contributes with weight g(w) = k^2 / (k^2 + w^2).  If we know an upper
bound Omega on every frequency (it follows from the Hamiltonian's norm, no
diagonalisation needed), we can choose weights w_j for sample times t_j so
that sum_j w_j cos(w t_j) ~= g(w) for all w in [0, Omega].  Then
Phi_S ~= sum_j w_j P_S(t_j) for ANY P_S built from those frequencies.

Naive choices (midpoint quantiles of the recombination-time distribution)
fail badly when the spin dynamics oscillates faster than the pair decays;
band-limited weights fix that with ~12 samples for the default model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import RadicalPair


def frequency_bound(pair: RadicalPair) -> float:
    """Upper bound on |E_m - E_n| from the norms of the Hamiltonian terms.

    ||omega b.S|| = omega/2 per electron and ||S.A.I|| <= (sum of singular
    values of A)/4, so the spectral width is at most twice their sum.
    """
    total = 2 * abs(pair.omega) / 2
    for n in pair.nuclei:
        total += np.sum(np.linalg.svd(n.A, compute_uv=False)) / 4
    return float(2 * total)


@dataclass(frozen=True)
class YieldQuadrature:
    times: np.ndarray
    weights: np.ndarray
    k: float
    omega_max: float
    max_kernel_error: float  # sup over [0, omega_max] of |sum w cos - g|

    def estimate(self, ps) -> float:
        return float(np.dot(self.weights, np.asarray(ps, dtype=float)))

    def error_bound(self) -> float:
        """Worst-case quadrature error for a P_S with |P_S| <= 1 coefficients:
        the kernel error times the total weight of the frequency components
        (which is <= 1 for a probability)."""
        return self.max_kernel_error


def band_limited_quadrature(k: float, omega_max: float, n: int, span: float | None = None,
                            n_freq: int = 4000) -> YieldQuadrature:
    """Least-squares weights on a uniform grid t_j = j * span / (n-1).

    If span is None, a few spans are tried and the one with the smallest
    worst-case kernel error is kept.
    """
    freqs = np.linspace(0.0, omega_max, n_freq)
    g = k**2 / (k**2 + freqs**2)
    dt_nyq = np.pi / omega_max
    spans = [span] if span is not None else list(np.linspace(0.6, 1.0, 9) * (n - 1) * dt_nyq)
    best = None
    for T in spans:
        t = np.linspace(0.0, T, n)
        A = np.cos(np.outer(freqs, t))
        w, *_ = np.linalg.lstsq(A, g, rcond=None)
        err = float(np.max(np.abs(A @ w - g)))
        if best is None or err < best.max_kernel_error:
            best = YieldQuadrature(times=t, weights=w, k=k, omega_max=omega_max, max_kernel_error=err)
    return best


def quadrature_for(pair: RadicalPair, n: int = 12) -> YieldQuadrature:
    return band_limited_quadrature(pair.k, frequency_bound(pair), n)
