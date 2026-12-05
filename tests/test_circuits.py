import numpy as np
import pytest
from qiskit import qasm2
from qiskit.quantum_info import Statevector

from robin import Nucleus, RadicalPair, singlet_probability
from robin.analysis import (
    exponential_quantiles,
    pair_distribution,
    readout_corrected_singlet,
    singlet_from_counts,
)
from robin.circuits import Point, copy_line, packed_circuit, to_qasm2


def _ps_from_statevector(qc, pair, n_points):
    w = len(copy_line(pair))
    roles = copy_line(pair)
    pr = Statevector(qc.remove_final_measurements(inplace=False)).probabilities_dict()
    out = []
    for i in range(n_points):
        e1 = i * w + roles.index("e1")
        e2 = i * w + roles.index("e2")
        out.append(sum(v for b, v in pr.items() if b[-1 - e1] == "1" and b[-1 - e2] == "1"))
    return out


PAIR1 = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=0.1)


@pytest.mark.parametrize("method,steps,tol", [("exact", 1, 1e-10), ("trotter", 60, 2e-3)])
def test_packed_circuit_matches_exact(method, steps, tol):
    pts = [Point(0.0, 0.7), Point(np.pi / 2, 0.7), Point(np.pi / 4, 3.0)]
    qc, _ = packed_circuit(PAIR1, pts, method=method, trotter_steps=steps)
    got = _ps_from_statevector(qc, PAIR1, len(pts))
    want = [singlet_probability(PAIR1, p.theta, [p.t])[0] for p in pts]
    assert np.allclose(got, want, atol=tol)


def test_two_radical_nuclei_exact():
    pair = RadicalPair(nuclei=(Nucleus.axial(4.0), Nucleus.from_diag(0.3, 0.6, 1.2, electron=1)), k=0.2)
    assert copy_line(pair) == ["a0", "n0", "e1", "e2", "n1", "a1"]
    pts = [Point(0.5, 1.3), Point(1.2, 2.1)]
    qc, _ = packed_circuit(pair, pts)
    got = _ps_from_statevector(qc, pair, 2)
    want = [singlet_probability(pair, p.theta, [p.t])[0] for p in pts]
    assert np.allclose(got, want, atol=1e-10)


def test_qasm_export_is_standard_and_small():
    pts = [Point(0.0, 0.7), Point(np.pi / 2, 0.7), Point(np.pi / 4, 3.0)]
    qc, _ = packed_circuit(PAIR1, pts)
    text = to_qasm2(qc)
    back = qasm2.loads(text)
    assert back.num_qubits == 12
    ops = back.count_ops()
    assert set(ops) <= {"u3", "cx", "measure", "barrier"}
    # one-nucleus copy: 1 (nucleus mixing) + 1 (singlet) + <=3 (propagator) + 1 (readout)
    assert ops.get("cx", 0) <= 3 * 6


def test_counts_analysis_and_readout_correction():
    counts = {"11 00": 30, "00 11": 50, "11 11": 20}
    ps = singlet_from_counts(counts, [(0, 1), (2, 3)])
    assert ps == pytest.approx([0.7, 0.5])
    p = pair_distribution(counts, 0, 1)
    assert p[3] == pytest.approx(0.7)
    # perfect readout -> unchanged
    assert readout_corrected_singlet(p, (0, 0), (0, 0)) == pytest.approx(0.7)
    # simulate symmetric 5% readout error on a pure |11>, then undo it
    e = 0.05
    M = np.array([[1 - e, e], [e, 1 - e]])
    noisy = np.kron(M, M) @ np.array([0, 0, 0, 1.0])
    assert readout_corrected_singlet(noisy, (e, e), (e, e)) == pytest.approx(1.0)


def test_quantile_yield_estimator_converges():
    from robin import singlet_yield

    t = exponential_quantiles(PAIR1.k, 4000)
    est = np.mean(singlet_probability(PAIR1, 0.0, t))
    assert est == pytest.approx(singlet_yield(PAIR1, 0.0), abs=0.01)
