import numpy as np
import pytest

from robin import Nucleus, RadicalPair, anisotropy, singlet_probability, singlet_yield


def test_no_couplings_singlet_stays_singlet():
    # equal Zeeman on both electrons commutes with S1.S2 -> singlet is stationary
    p = RadicalPair(nuclei=(), omega=1.0, k=0.1)
    assert np.allclose(singlet_probability(p, 0.3, [0, 1, 7.5]), 1.0)
    assert singlet_yield(p, 0.3) == pytest.approx(1.0)


def test_initial_singlet_probability_is_one():
    p = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=0.1)
    assert singlet_probability(p, 1.1, [0.0])[0] == pytest.approx(1.0)


def test_fast_recombination_gives_unit_yield():
    p = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=1e6)
    assert singlet_yield(p, 0.7) == pytest.approx(1.0, abs=1e-6)


def test_isotropic_hyperfine_has_no_compass():
    p = RadicalPair(nuclei=(Nucleus.isotropic(10.0),), k=0.1)
    delta, _, _ = anisotropy(p)
    assert delta < 1e-10


def test_axial_hyperfine_has_compass():
    p = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=0.1)
    delta, th, ys = anisotropy(p)
    assert delta > 0.2
    assert ys[0] > ys[-1]  # field along the hyperfine axis gives more singlet


def test_yield_matches_time_integral():
    p = RadicalPair(nuclei=(Nucleus.axial(3.0), Nucleus.from_diag(0.5, 0.5, 1.5, electron=1)), k=0.5)
    t = np.linspace(0, 40, 40001)
    ps = singlet_probability(p, 0.9, t)
    integral = np.trapezoid(p.k * np.exp(-p.k * t) * ps, t)
    assert integral == pytest.approx(singlet_yield(p, 0.9), abs=2e-4)


def test_probabilities_bounded():
    p = RadicalPair(nuclei=(Nucleus.axial(5.0), Nucleus.isotropic(1.0)), k=0.1)
    ps = singlet_probability(p, 0.4, np.linspace(0, 20, 200))
    assert ps.min() >= -1e-12 and ps.max() <= 1 + 1e-12


def test_yield_symmetric_under_field_reversal():
    p = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=0.1)
    assert singlet_yield(p, 0.3) == pytest.approx(singlet_yield(p, np.pi - 0.3))
