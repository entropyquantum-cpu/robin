import numpy as np
import pytest

from robin import Nucleus, RadicalPair, singlet_probability, singlet_yield
from robin.analysis import exponential_quantiles
from robin.experiment import CompassExperiment, depolarised_correction
from robin.quadrature import band_limited_quadrature, frequency_bound, quadrature_for


def _true_width(pair):
    return max(np.ptp(np.linalg.eigvalsh(pair.hamiltonian(th))) for th in np.linspace(0, np.pi, 13))


@pytest.mark.parametrize("a", [1.0, 5.0, 10.0])
def test_frequency_bound_is_an_upper_bound(a):
    pair = RadicalPair(nuclei=(Nucleus.axial(a), Nucleus.from_diag(0.2, 0.4, 0.9, electron=1)))
    assert frequency_bound(pair) >= _true_width(pair) - 1e-9


def test_band_limited_beats_quantiles():
    pair = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=1.0)
    q = quadrature_for(pair, 12)
    t_naive = exponential_quantiles(pair.k, 12)
    for th in (0.0, np.pi / 2):
        exact = singlet_yield(pair, th)
        good = q.estimate(singlet_probability(pair, th, q.times))
        naive = np.mean(singlet_probability(pair, th, t_naive))
        assert abs(good - exact) < 0.005
        assert abs(good - exact) < abs(naive - exact)


def test_kernel_error_bounds_actual_error():
    pair = RadicalPair(nuclei=(Nucleus.axial(5.0),), k=0.5)
    q = quadrature_for(pair, 12)
    for th in np.linspace(0, np.pi / 2, 5):
        err = abs(q.estimate(singlet_probability(pair, th, q.times)) - singlet_yield(pair, th))
        assert err <= q.error_bound() + 1e-9


def test_quadrature_weights_sum_to_about_one():
    q = band_limited_quadrature(k=1.0, omega_max=7.0, n=12)
    # constant signal P_S = 1 must give yield 1 (kernel at w = 0 is 1)
    assert q.estimate(np.ones(12)) == pytest.approx(1.0, abs=q.max_kernel_error + 1e-9)


def test_experiment_layout_and_scoring():
    pair = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=1.0)
    exp = CompassExperiment.build(pair, [0.0, np.pi / 2], n_times=12)
    assert len(exp.points) == 24 and exp.n_circuits == 8
    circs = exp.circuits()
    assert all(qc.num_qubits == 12 for qc, _ in circs)
    s = exp.score(exp.exact_ps())
    assert s["ps_mae"] == 0.0
    assert s["contrast"] == pytest.approx(s["exact_contrast"], abs=0.005)


def test_ps_from_counts_roundtrip():
    pair = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=1.0)
    exp = CompassExperiment.build(pair, [0.0, np.pi / 2], n_times=3)  # 6 points, 2 circuits
    # fake counts: in circuit 0 all three copies read singlet (11 on each pair)
    c0 = {"111111": 100}
    c1 = {"000000": 100}
    ps = exp.ps_from_counts([c0, c1])
    assert ps.tolist() == [1, 1, 1, 0, 0, 0]


def test_depolarised_correction_inverts_model():
    p_ideal = np.array([1.0, 0.3, 0.0])
    f = 0.8
    noisy = f * p_ideal + (1 - f) / 4
    assert np.allclose(depolarised_correction(noisy, f), p_ideal)


def test_noisy_simulation_small():
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import transpile
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["cx"])
    sim = aer.AerSimulator(noise_model=nm)
    pair = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=1.0)
    exp = CompassExperiment.build(pair, [0.0, np.pi / 2], n_times=12)
    tqcs = [transpile(qc, basis_gates=["u3", "cx"], optimization_level=1) for qc, _ in exp.circuits()]
    res = sim.run(tqcs, shots=2000, seed_simulator=3).result()
    ps = exp.ps_from_counts([res.get_counts(i) for i in range(len(tqcs))])
    s = exp.score(ps)
    assert s["ps_mae"] < 0.05
    assert abs(s["contrast"] - s["exact_contrast"]) < 0.05
