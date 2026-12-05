"""Circuits whose measured bits give the singlet probability P_S(t).

One "copy" of the experiment uses n_spins + n_nuclei qubits laid out as a
line   ancilla_j - nucleus_j - ... - e1 - e2   for the one-nucleus model:

    a  : purification ancilla.  H(a) CX(a, n) makes a Bell pair, so the
         nucleus alone is maximally mixed (an unpolarised nucleus at body
         temperature) while the circuit stays pure.
    n  : nuclear spin.
    e1 : electron of radical 1 (carries the hyperfine coupling).
    e2 : electron of radical 2 (Zeeman only in the one-nucleus model).

Singlet preparation:   X(e1) X(e2) H(e1) CX(e1, e2)  ->  (|01> - |10>)/sqrt2.
Singlet readout: the inverse, CX(e1, e2) H(e1), maps the singlet to |11>,
so P_S = probability that both electron bits read 1.

Time evolution
--------------
* ``method="exact"``: the full spin propagator exp(-iHt) is inserted as one
  unitary block (fine for up to ~3 spins; the compiler synthesises it).
  When all nuclei sit on electron 1, electron 2 only precesses, so its
  propagator is a separate single-qubit gate and the coupled block is
  e1 + nuclei only (2-qubit block = at most 3 CZ for one nucleus).
* ``method="trotter"``: first-order Trotter steps of Zeeman rotations and
  one 2-qubit block exp(-i dt S.A.I) per electron-nucleus pair.

Packing: :func:`packed_circuit` places several independent copies (different
angles/times) side by side in one circuit, e.g. three 4-qubit lines on a
12-qubit ring, so one hardware circuit yields three P_S(t) points.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from scipy.linalg import expm

from .model import SPIN, RadicalPair, field_direction


@dataclass(frozen=True)
class Point:
    """One requested measurement: field angle theta (and phi) at time t."""

    theta: float
    t: float
    phi: float = 0.0


def _single_spin_h(pair: RadicalPair, theta: float, phi: float) -> np.ndarray:
    b = field_direction(theta, phi)
    return pair.omega * sum(b[i] * SPIN[i] for i in range(3))


def _hyperfine_h(A: np.ndarray) -> np.ndarray:
    """S.A.I on (electron, nucleus), electron = left kron factor."""
    return sum(A[i, l] * np.kron(SPIN[i], SPIN[l]) for i in range(3) for l in range(3))


def _local_block(pair: RadicalPair, electron: int, theta: float, phi: float) -> tuple[np.ndarray, list[int]]:
    """Hamiltonian of one electron plus its own nuclei (electron = first factor).

    Returns (H, nucleus_indices).  Valid as an exact decomposition because the
    two electrons interact only through the initial state and the readout.
    """
    idx = [j for j, n in enumerate(pair.nuclei) if n.electron == electron]
    m = 1 + len(idx)
    dim = 2**m
    H = np.zeros((dim, dim), dtype=complex)

    def op(single, site):
        mats = [np.eye(2, dtype=complex)] * m
        mats[site] = single
        out = mats[0]
        for x in mats[1:]:
            out = np.kron(out, x)
        return out

    hz = _single_spin_h(pair, theta, phi)
    H += op(hz, 0)
    for s, j in enumerate(idx):
        A = pair.nuclei[j].A
        for i in range(3):
            for l in range(3):
                if A[i, l] != 0.0:
                    H += A[i, l] * op(SPIN[i], 0) @ op(SPIN[l], 1 + s)
    return H, idx


def _qiskit_unitary(U: np.ndarray, label: str) -> UnitaryGate:
    return UnitaryGate(U, label=label)


def _apply_block(qc: QuantumCircuit, U: np.ndarray, qubits: list[int], label: str) -> None:
    """Apply U given in 'first qubit = most significant' ordering."""
    # qiskit is little-endian: matrix index = q0 + 2 q1 + ..., i.e. the LAST
    # listed qubit is the most significant -> reverse our list.
    qc.append(_qiskit_unitary(U, label), list(reversed(qubits)))


def copy_width(pair: RadicalPair) -> int:
    """Qubits per copy: 2 electrons + each nucleus + one ancilla per nucleus."""
    return 2 + 2 * pair.n_nuclei


def copy_line(pair: RadicalPair) -> list[str]:
    """Role of each qubit of one copy, in line order (for a 1-nucleus pair:
    ['a0', 'n0', 'e1', 'e2']).  Nuclei of electron 2 go after e2."""
    left = [j for j, n in enumerate(pair.nuclei) if n.electron == 0]
    right = [j for j, n in enumerate(pair.nuclei) if n.electron == 1]
    roles = []
    for j in left:
        roles += [f"a{j}", f"n{j}"]
    roles += ["e1", "e2"]
    for j in right:
        roles += [f"n{j}", f"a{j}"]
    return roles


def append_copy(
    qc: QuantumCircuit,
    pair: RadicalPair,
    point: Point,
    qubits: Sequence[int],
    method: str = "exact",
    trotter_steps: int = 4,
) -> dict:
    """Append one prepare-evolve-readout copy on the given qubits.

    qubits are in :func:`copy_line` order.  Returns role -> qubit map.
    """
    roles = copy_line(pair)
    if len(qubits) != len(roles):
        raise ValueError(f"need {len(roles)} qubits, got {len(qubits)}")
    q = dict(zip(roles, qubits))
    e1, e2 = q["e1"], q["e2"]
    # nuclei: maximally mixed via purification
    for j in range(pair.n_nuclei):
        qc.h(q[f"a{j}"])
        qc.cx(q[f"a{j}"], q[f"n{j}"])
    # electron singlet
    qc.x(e1)
    qc.x(e2)
    qc.h(e1)
    qc.cx(e1, e2)
    qc.barrier(list(qubits))
    if method == "exact":
        for e, eq in ((0, e1), (1, e2)):
            H, idx = _local_block(pair, e, point.theta, point.phi)
            U = expm(-1j * H * point.t)
            _apply_block(qc, U, [eq] + [q[f"n{j}"] for j in idx], f"U{e+1}")
    elif method == "stepped":
        # exact propagator split into equal steps separated by barriers, so the
        # gate count (and the hardware noise) grows linearly with t, like spin
        # relaxation in a real radical pair.  trotter_steps = number of steps.
        m = max(1, int(trotter_steps))
        blocks = []
        for e, eq in ((0, e1), (1, e2)):
            H, idx = _local_block(pair, e, point.theta, point.phi)
            blocks.append((expm(-1j * H * point.t / m), [eq] + [q[f"n{j}"] for j in idx], f"U{e+1}"))
        for s in range(m):
            for U, qs, lab in blocks:
                _apply_block(qc, U, qs, lab)
            if s < m - 1:
                qc.barrier(list(qubits))
    elif method == "trotter":
        dt = point.t / trotter_steps
        hz = _single_spin_h(pair, point.theta, point.phi)
        Uz = expm(-1j * hz * dt)
        Uhf = [expm(-1j * _hyperfine_h(n.A) * dt) for n in pair.nuclei]
        for _ in range(trotter_steps):
            for eq in (e1, e2):
                _apply_block(qc, Uz, [eq], "Z")
            for j, n in enumerate(pair.nuclei):
                eq = e1 if n.electron == 0 else e2
                _apply_block(qc, Uhf[j], [eq, q[f"n{j}"]], "HF")
    else:
        raise ValueError("method must be 'exact', 'stepped' or 'trotter'")
    qc.barrier(list(qubits))
    qc.cx(e1, e2)
    qc.h(e1)
    return q


def packed_circuit(
    pair: RadicalPair,
    points: Sequence[Point],
    method: str = "exact",
    trotter_steps: int = 4,
    name: str | None = None,
) -> tuple[QuantumCircuit, list[tuple[int, int]]]:
    """Several copies side by side, each measured on its two electron bits.

    Returns (circuit, electron_clbits) where electron_clbits[i] = (c_e1, c_e2)
    for points[i].  Only the electron qubits are measured.
    """
    w = copy_width(pair)
    nq = w * len(points)
    qc = QuantumCircuit(nq, 2 * len(points), name=name or "robin")
    clbits = []
    for i, pt in enumerate(points):
        qubits = list(range(i * w, (i + 1) * w))
        steps = trotter_steps(pt) if callable(trotter_steps) else trotter_steps
        q = append_copy(qc, pair, pt, qubits, method, steps)
        qc.measure(q["e1"], 2 * i)
        qc.measure(q["e2"], 2 * i + 1)
        clbits.append((2 * i, 2 * i + 1))
    return qc, clbits


def to_qasm2(qc: QuantumCircuit, basis=("u3", "cx")) -> str:
    """Decompose unitary blocks into qelib1.inc gates and export OpenQASM 2.0.

    The default basis (u3, cx) is defined in the standard qelib1.inc, so the
    text parses with any strict OpenQASM 2 reader.
    """
    from qiskit import qasm2, transpile

    tqc = transpile(qc, basis_gates=list(basis), optimization_level=1)
    return qasm2.dumps(tqc)
