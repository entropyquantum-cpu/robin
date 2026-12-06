"""A compass experiment: field angles x quadrature times, packed into circuits.

An experiment measures P_S(t_j) at every quadrature time for each field angle,
packs `copies_per_circuit` points into each circuit (three 4-qubit lines on a
12-qubit ring for the one-nucleus model) and turns counts back into P_S,
yields and the compass contrast.

Noise correction ("depolarised-pair model"): a fully scrambled electron pair
reads singlet with probability 1/4, so a measured value is modelled as
p = f * p_ideal + (1 - f) / 4.  Every circuit includes reference copies at
t = 0 run through a propagator with the same gate structure whose ideal
answer is known (P_S = 1), giving f per circuit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .analysis import singlet_from_counts
from .circuits import Point, packed_circuit, to_qasm2
from .model import RadicalPair, singlet_probability, singlet_yield
from .quadrature import YieldQuadrature, quadrature_for


@dataclass
class CompassExperiment:
    pair: RadicalPair
    thetas: Sequence[float]
    quadrature: YieldQuadrature
    copies_per_circuit: int = 3
    points: list = field(default_factory=list)
    method: str = "exact"
    step_dt: float | None = None  # for method="stepped": time per exact step

    @staticmethod
    def build(pair: RadicalPair, thetas: Sequence[float], n_times: int = 12, copies_per_circuit: int | None = None,
              method: str = "exact", step_dt: float | None = None, max_qubits: int = 12):
        """copies_per_circuit defaults to as many copies as fit in max_qubits."""
        from .circuits import copy_width

        if copies_per_circuit is None:
            copies_per_circuit = max(1, max_qubits // copy_width(pair))
        quad = quadrature_for(pair, n_times)
        exp = CompassExperiment(pair, list(thetas), quad, copies_per_circuit, method=method, step_dt=step_dt)
        exp.points = [Point(th, float(t)) for th in exp.thetas for t in quad.times]
        return exp

    @property
    def n_circuits(self) -> int:
        return -(-len(self.points) // self.copies_per_circuit)

    def steps(self, point: Point) -> int:
        if self.method != "stepped" or not self.step_dt:
            return 1
        return max(1, int(round(point.t / self.step_dt)))

    def circuits(self):
        out = []
        c = self.copies_per_circuit
        for i in range(self.n_circuits):
            chunk = self.points[i * c:(i + 1) * c]
            qc, clbits = packed_circuit(self.pair, chunk, method=self.method, trotter_steps=self.steps,
                                        name=f"robin_{i}")
            out.append((qc, clbits))
        return out

    def qasm(self) -> list[str]:
        return [to_qasm2(qc) for qc, _ in self.circuits()]

    def exact_ps(self) -> np.ndarray:
        return np.array([singlet_probability(self.pair, p.theta, [p.t])[0] for p in self.points])

    def ps_from_counts(self, counts_list: Sequence[Mapping[str, int]]) -> np.ndarray:
        circs = self.circuits()
        ps = []
        for (qc, clbits), counts in zip(circs, counts_list):
            ps.extend(singlet_from_counts(counts, clbits))
        return np.array(ps[: len(self.points)])

    def yields(self, ps: Sequence[float]) -> np.ndarray:
        ps = np.asarray(ps, dtype=float)
        n = len(self.quadrature.times)
        return np.array([self.quadrature.estimate(ps[i * n:(i + 1) * n]) for i in range(len(self.thetas))])

    def exact_yields(self) -> np.ndarray:
        return np.array([singlet_yield(self.pair, th) for th in self.thetas])

    def score(self, ps: Sequence[float]) -> dict:
        """Compare measured P_S values with exact ones."""
        ps = np.asarray(ps, dtype=float)
        ex = self.exact_ps()
        y = self.yields(ps)
        ye = self.exact_yields()
        return {
            "ps_mae": float(np.mean(np.abs(ps - ex))),
            "yields": y.tolist(),
            "exact_yields": ye.tolist(),
            "contrast": float(y[0] - y[-1]),
            "exact_contrast": float(ye[0] - ye[-1]),
            "quadrature_yields_from_exact_ps": self.yields(ex).tolist(),
        }


def depolarised_correction(p, f):
    """Invert p = f * p_ideal + (1 - f) / 4."""
    return (np.asarray(p, dtype=float) - (1 - f) / 4) / f


def fit_relaxation(exp: CompassExperiment, ps: Sequence[float], rates=None) -> dict:
    """Fit one electron-spin relaxation rate r to measured P_S values.

    Model: the exact radical pair plus isotropic random-field relaxation of
    both electrons (see robin.model.liouvillian).  For method="stepped" the
    chip's error per step accumulates with t, so r is the chip's "equivalent
    relaxation rate" in units of the Larmor frequency.
    Returns the best rate, its residual and the yields/contrast it implies.
    """
    from .model import singlet_probability_relaxed, singlet_yield_relaxed

    from scipy.optimize import minimize_scalar

    ps = np.asarray(ps, dtype=float)
    if rates is None:
        rates = np.concatenate([[0.0], np.geomspace(1e-3, 3.0, 40)])

    def model(r):
        return np.concatenate([singlet_probability_relaxed(exp.pair, th, exp.quadrature.times, r)
                               for th in exp.thetas])

    def sse(r):
        return float(np.sum((model(r) - ps) ** 2))

    grid = [(sse(r), float(r)) for r in rates]
    i = int(np.argmin([g[0] for g in grid]))
    lo = rates[max(0, i - 1)]
    hi = rates[min(len(rates) - 1, i + 1)]
    best_sse, r = grid[i]
    if hi > lo:
        opt = minimize_scalar(sse, bounds=(lo, hi), method="bounded", options={"xatol": 1e-6})
        if opt.fun < best_sse:
            best_sse, r = float(opt.fun), float(opt.x)
    ys = [singlet_yield_relaxed(exp.pair, th, r) for th in exp.thetas]
    return {"rate": r, "rms": float(np.sqrt(best_sse / len(ps))), "model_yields": ys,
            "model_contrast": float(ys[0] - ys[-1])}
