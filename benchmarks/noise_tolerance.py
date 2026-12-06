"""Noise-channel tolerance map of the compass contrast (exact numerics, no sampling).

For each model and each noise channel: contrast relative to the noiseless
value at several rates, and the rate at which it halves.  Writes
benchmarks/results/noise_tolerance.json.

usage: python benchmarks/noise_tolerance.py
"""
import json

import numpy as np

from robin import Nucleus, RadicalPair
from robin.noise import CHANNELS, contrast, half_contrast_rate, tolerance_curve

RATES = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
MODELS = {
    "axial_z_a10_k1": RadicalPair(nuclei=(Nucleus.axial(10.0),), k=1.0),
    "axial_z_a10_k0.1": RadicalPair(nuclei=(Nucleus.axial(10.0),), k=0.1),
    "axial_x_a10_k1": RadicalPair(nuclei=(Nucleus.from_diag(10.0, 0.0, 0.0),), k=1.0),
    "two_nuclei_k1": RadicalPair(nuclei=(Nucleus.axial(6.0, 0), Nucleus.from_diag(0.2, 0.2, 1.0, 1)), k=1.0),
}


def main():
    out = {"rates": RATES, "models": {}}
    for name, pair in MODELS.items():
        row = {"contrast": contrast(pair), "channels": {}}
        for ch in CHANNELS:
            row["channels"][ch] = {"half_rate": half_contrast_rate(pair, ch),
                                   "relative": tolerance_curve(pair, ch, RATES).round(4).tolist()}
        out["models"][name] = row
        print(name, "contrast %.4f" % row["contrast"],
              {ch: round(v["half_rate"], 3) for ch, v in row["channels"].items()})
    json.dump(out, open("benchmarks/results/noise_tolerance.json", "w"), indent=1)


if __name__ == "__main__":
    main()
