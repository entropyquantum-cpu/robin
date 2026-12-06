import numpy as np
import pytest

from robin.model import Nucleus, RadicalPair, singlet_yield, singlet_yield_relaxed
from robin.noise import (CHANNELS, Noise, contrast, fit_noise, half_contrast_rate, noisy_singlet_probability,
                         noisy_singlet_yield, tolerance_curve)

PAIR = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=1.0)


def test_noiseless_matches_closed_system():
    for th in (0.0, 0.7, np.pi / 2):
        assert noisy_singlet_yield(PAIR, th, Noise()) == pytest.approx(singlet_yield(PAIR, th), abs=1e-10)


def test_isotropic_relaxation_matches_model_module():
    for r in (0.01, 0.3):
        assert noisy_singlet_yield(PAIR, 0.3, Noise(electron_relax=r)) == pytest.approx(
            singlet_yield_relaxed(PAIR, 0.3, r), abs=1e-10)


def test_depolarisation_scales_contrast_exactly():
    c = contrast(PAIR)
    assert contrast(PAIR, f=0.9) == pytest.approx(0.9 * c, abs=1e-12)


def test_probabilities_physical_and_relax_to_quarter():
    t = np.linspace(0, 40, 50)
    for ch in CHANNELS:
        ps = noisy_singlet_probability(PAIR, 0.4, t, Noise.single(ch, 0.5))
        assert ps[0] == pytest.approx(1.0, abs=1e-9)
        assert np.all(ps > -1e-9) and np.all(ps < 1 + 1e-9)
    late = noisy_singlet_probability(PAIR, 0.4, [200.0], Noise(electron_relax=1.0))[0]
    assert late == pytest.approx(0.25, abs=1e-6)


def test_noise_commuting_with_hyperfine_axis_is_tolerated():
    # Axial coupling along z: z dephasing commutes with S_z I_z and costs little.
    r_relax = half_contrast_rate(PAIR, "electron_relax")
    r_deph = half_contrast_rate(PAIR, "electron_dephase")
    assert 0.1 < r_relax < 0.3
    assert r_deph > 10 * r_relax
    assert half_contrast_rate(PAIR, "nuclear_depol") > 30 * r_relax
    # Same coupling along x: z dephasing no longer commutes and is as harmful as relaxation.
    px = RadicalPair(nuclei=(Nucleus.from_diag(10.0, 0.0, 0.0),), k=1.0)
    assert half_contrast_rate(px, "electron_dephase") == pytest.approx(r_relax, rel=0.05)


def test_tolerance_curve_monotone_for_relaxation():
    rel = tolerance_curve(PAIR, "electron_relax", [0.0, 0.01, 0.1, 1.0])
    assert rel[0] == pytest.approx(1.0)
    assert np.all(np.diff(rel) < 0)


def test_fit_recovers_synthetic_rates():
    from robin.quadrature import quadrature_for
    times = quadrature_for(PAIR, 12).times
    th = [0.0, np.pi / 2]
    true = Noise(electron_relax=0.02, nuclear_depol=0.2)
    ps = np.concatenate([noisy_singlet_probability(PAIR, x, times, true, f=0.95) for x in th])
    fit = fit_noise(PAIR, th, times, ps, ("electron_relax", "nuclear_depol"), fit_f=True)
    assert fit["rms"] < 1e-6
    assert fit["f"] == pytest.approx(0.95, abs=1e-4)
    assert fit["rates"]["electron_relax"] == pytest.approx(0.02, rel=1e-2)


def test_bad_inputs():
    with pytest.raises(ValueError):
        Noise(electron_relax=-1)
    with pytest.raises(ValueError):
        Noise.single("phonons", 0.1)
    iso = RadicalPair(nuclei=(Nucleus.isotropic(5.0),), k=1.0)
    with pytest.raises(ValueError):
        tolerance_curve(iso, "electron_relax", [0.1])
