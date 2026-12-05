"""From measured counts to singlet probabilities and yields."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def _bit(bitstring: str, clbit: int) -> int:
    s = bitstring.replace(" ", "")
    return int(s[len(s) - 1 - clbit])  # qiskit: clbit 0 is the rightmost char


def singlet_from_counts(counts: Mapping[str, int], clbits: Sequence[tuple[int, int]]) -> list[float]:
    """P_S for each copy = fraction of shots with both electron bits = 1."""
    shots = sum(counts.values())
    out = []
    for c1, c2 in clbits:
        n11 = sum(v for b, v in counts.items() if _bit(b, c1) == 1 and _bit(b, c2) == 1)
        out.append(n11 / shots)
    return out


def pair_distribution(counts: Mapping[str, int], c1: int, c2: int) -> np.ndarray:
    """Marginal distribution over (e1, e2) bits, index = 2*b1 + b2."""
    shots = sum(counts.values())
    p = np.zeros(4)
    for b, v in counts.items():
        p[2 * _bit(b, c1) + _bit(b, c2)] += v
    return p / shots


def readout_corrected_singlet(p_pair: np.ndarray, e1: tuple[float, float], e2: tuple[float, float]) -> float:
    """Undo independent readout errors on the two electron bits.

    e = (p(read 1 | prepared 0), p(read 0 | prepared 1)) for each bit.
    Returns the corrected probability of (1,1) (not clipped).
    """
    def M(e):
        a, b = e
        return np.array([[1 - a, b], [a, 1 - b]])

    A = np.kron(M(e1), M(e2))
    p = np.linalg.solve(A, np.asarray(p_pair, dtype=float))
    return float(p[3])


def exponential_quantiles(k: float, n: int) -> np.ndarray:
    """Midpoint quantiles of the recombination-time distribution Exp(k)."""
    u = (np.arange(n) + 0.5) / n
    return -np.log1p(-u) / k


def yield_from_samples(ps: Sequence[float]) -> float:
    """Singlet yield estimate = mean of P_S at exponential quantile times."""
    return float(np.mean(ps))
