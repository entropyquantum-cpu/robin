"""Exact classical reference for a radical pair with a few spin-1/2 nuclei.

Conventions
-----------
* Spins are spin-1/2, S = sigma / 2.
* Energies are angular frequencies in units of the electron Larmor frequency
  of the reference field: omega = gamma_e * B.  For the geomagnetic field
  (50 microtesla) omega = 8.8e6 rad/s, so one time unit is about 114 ns.
* Hilbert space ordering (for the dense matrices in this module):
  electron 1, electron 2, then nuclei in the order given.
* Hamiltonian
      H = omega * b . (S1 + S2) + sum_j S_{e(j)} . A_j . I_j
  with b the unit field direction.  Nuclear Zeeman terms are neglected
  (they are ~1000x smaller), as is usual in compass models.
* The pair starts in the electron singlet with all nuclei maximally mixed,
  rho0 = P_S / M with M = 2**n_nuclei.
* Singlet yield with first-order recombination at rate k (same for singlet
  and triplet, the "exponential model"):
      Phi_S = int_0^inf k exp(-k t) P_S(t) dt
            = (1/M) sum_{m,n} |<m|P_S|n>|^2 k^2 / (k^2 + w_mn^2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import reduce
from typing import Sequence

import numpy as np

SX = np.array([[0, 1], [1, 0]], dtype=complex) / 2
SY = np.array([[0, -1j], [1j, 0]], dtype=complex) / 2
SZ = np.array([[1, 0], [0, -1]], dtype=complex) / 2
I2 = np.eye(2, dtype=complex)
SPIN = (SX, SY, SZ)


def field_direction(theta: float, phi: float = 0.0) -> np.ndarray:
    """Unit vector of the magnetic field; theta is measured from the z axis."""
    return np.array(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )


@dataclass(frozen=True)
class Nucleus:
    """A spin-1/2 nucleus coupled to one of the two electrons.

    tensor: 3x3 hyperfine tensor A (angular frequency, same units as omega).
    electron: 0 (radical 1) or 1 (radical 2).
    """

    tensor: tuple
    electron: int = 0

    @staticmethod
    def axial(a: float, electron: int = 0) -> "Nucleus":
        """Purely axial coupling a * S_z I_z (the classic compass toy model)."""
        return Nucleus(tensor=tuple(map(tuple, np.diag([0.0, 0.0, a]))), electron=electron)

    @staticmethod
    def from_diag(ax: float, ay: float, az: float, electron: int = 0) -> "Nucleus":
        return Nucleus(tensor=tuple(map(tuple, np.diag([ax, ay, az]))), electron=electron)

    @staticmethod
    def isotropic(a: float, electron: int = 0) -> "Nucleus":
        return Nucleus.from_diag(a, a, a, electron)

    @property
    def A(self) -> np.ndarray:
        return np.array(self.tensor, dtype=float)


@dataclass(frozen=True)
class RadicalPair:
    """Two electron spins plus spin-1/2 nuclei.

    omega: electron Larmor frequency of the applied field (default 1 = unit).
    nuclei: hyperfine-coupled nuclei.
    k: recombination rate (same units as omega).
    """

    nuclei: tuple = field(default_factory=tuple)
    omega: float = 1.0
    k: float = 0.1

    @property
    def n_nuclei(self) -> int:
        return len(self.nuclei)

    @property
    def n_spins(self) -> int:
        return 2 + self.n_nuclei

    @property
    def dim(self) -> int:
        return 2 ** self.n_spins

    # ---- operators -----------------------------------------------------
    def _op(self, single: np.ndarray, site: int) -> np.ndarray:
        mats = [I2] * self.n_spins
        mats[site] = single
        return reduce(np.kron, mats)

    def hamiltonian(self, theta: float, phi: float = 0.0) -> np.ndarray:
        b = field_direction(theta, phi)
        H = np.zeros((self.dim, self.dim), dtype=complex)
        for e in (0, 1):
            for i in range(3):
                if b[i] != 0.0:
                    H += self.omega * b[i] * self._op(SPIN[i], e)
        for j, nuc in enumerate(self.nuclei):
            A = nuc.A
            site = 2 + j
            for i in range(3):
                for l in range(3):
                    if A[i, l] != 0.0:
                        H += A[i, l] * self._op(SPIN[i], nuc.electron) @ self._op(SPIN[l], site)
        return H

    def singlet_projector(self) -> np.ndarray:
        s1s2 = sum(self._op(SPIN[i], 0) @ self._op(SPIN[i], 1) for i in range(3))
        return 0.25 * np.eye(self.dim) - s1s2

    def initial_state(self) -> np.ndarray:
        return self.singlet_projector() / 2 ** self.n_nuclei


def singlet_probability(pair: RadicalPair, theta: float, times: Sequence[float], phi: float = 0.0) -> np.ndarray:
    """Exact P_S(t) for each time, nuclei initially maximally mixed."""
    H = pair.hamiltonian(theta, phi)
    E, V = np.linalg.eigh(H)
    P = V.conj().T @ pair.singlet_projector() @ V
    M = 2 ** pair.n_nuclei
    W = np.abs(P) ** 2 / M
    dE = E[:, None] - E[None, :]
    out = []
    for t in np.atleast_1d(np.asarray(times, dtype=float)):
        out.append(float(np.real(np.sum(W * np.cos(dE * t)))))
    return np.array(out)


def singlet_yield(pair: RadicalPair, theta: float, phi: float = 0.0, k: float | None = None) -> float:
    """Exact singlet yield Phi_S for the exponential recombination model."""
    k = pair.k if k is None else k
    H = pair.hamiltonian(theta, phi)
    E, V = np.linalg.eigh(H)
    P = V.conj().T @ pair.singlet_projector() @ V
    M = 2 ** pair.n_nuclei
    dE = E[:, None] - E[None, :]
    return float(np.sum(np.abs(P) ** 2 * k**2 / (k**2 + dE**2)) / M)


def liouvillian(pair: RadicalPair, theta: float, relax_rate: float = 0.0, phi: float = 0.0) -> np.ndarray:
    """Liouville-space generator (column-stacking vec) with electron-spin relaxation.

    Each electron spin feels isotropic random fields: Pauli dissipators X, Y, Z
    with rate relax_rate / 4 each, so its Bloch vector decays as
    exp(-relax_rate * t), i.e. T1 = T2 = 1 / relax_rate.  Nuclei do not relax
    (their relaxation is far slower).
    """
    H = pair.hamiltonian(theta, phi)
    d = pair.dim
    Id = np.eye(d)
    L = -1j * (np.kron(Id, H) - np.kron(H.T, Id))
    if relax_rate > 0:
        g = relax_rate / 4
        for e in (0, 1):
            for S in SPIN:
                A = pair._op(2 * S, e)  # Pauli on electron e
                L += g * (np.kron(A.conj(), A) - np.kron(Id, Id))  # A^2 = 1
    return L


def singlet_probability_relaxed(pair: RadicalPair, theta: float, times, relax_rate: float, phi: float = 0.0) -> np.ndarray:
    """P_S(t) with electron-spin relaxation (exact, Liouville space)."""
    L = liouvillian(pair, theta, relax_rate, phi)
    rho0 = pair.initial_state().reshape(-1, order="F")
    ps_vec = pair.singlet_projector().reshape(-1, order="F")
    # one eigendecomposition serves every time point
    lam, R = np.linalg.eig(L)
    c = np.linalg.solve(R, rho0)
    left = ps_vec.conj() @ R
    ts = np.atleast_1d(np.asarray(times, dtype=float))
    vals = (left * c)[None, :] * np.exp(np.outer(ts, lam))
    return np.real(vals.sum(axis=1))


def singlet_yield_relaxed(pair: RadicalPair, theta: float, relax_rate: float, phi: float = 0.0, k: float | None = None) -> float:
    """Phi_S = k Tr[P_S (k - L)^-1 rho0] with electron-spin relaxation."""
    k = pair.k if k is None else k
    L = liouvillian(pair, theta, relax_rate, phi)
    rho0 = pair.initial_state().reshape(-1, order="F")
    ps_vec = pair.singlet_projector().reshape(-1, order="F")
    x = np.linalg.solve(k * np.eye(L.shape[0]) - L, rho0)
    return float(np.real(k * np.vdot(ps_vec, x)))


def anisotropy(pair: RadicalPair, thetas: Sequence[float] | None = None, phi: float = 0.0, k: float | None = None):
    """Compass contrast: (max - min) of the singlet yield over field angles.

    Returns (delta, thetas, yields).
    """
    if thetas is None:
        thetas = np.linspace(0, np.pi / 2, 19)
    ys = np.array([singlet_yield(pair, th, phi, k) for th in thetas])
    return float(ys.max() - ys.min()), np.asarray(thetas), ys
