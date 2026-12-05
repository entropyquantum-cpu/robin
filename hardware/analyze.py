"""Score a hardware (or simulator) result for compass_job.json.

usage: python hardware/analyze.py hardware/compass_job.json result.json
result.json: {"counts": [ {bitstring: n, ...}, ... ]} in circuit order
(the quantum_result output can be saved as-is if it has a "counts" list).
"""
import json
import sys

import numpy as np

from robin import Nucleus, RadicalPair
from robin.experiment import CompassExperiment, depolarised_correction


def main():
    job = json.load(open(sys.argv[1]))
    res = json.load(open(sys.argv[2]))
    counts = res["counts"]
    pair = RadicalPair(nuclei=(Nucleus.axial(job["model"]["a"]),), k=job["model"]["k"])
    exp = CompassExperiment.build(pair, job["thetas"], n_times=len(job["times"]))
    assert np.allclose(exp.quadrature.times, job["times"])
    ps = exp.ps_from_counts(counts)
    n = len(job["times"])
    f = (np.mean([ps[i * n] for i in range(len(exp.thetas))]) - 0.25) / 0.75
    out = {"raw": exp.score(ps), "t0_f": f, "corrected_t0": exp.score(depolarised_correction(ps, f)),
           "ps": ps.tolist(), "exact_ps": exp.exact_ps().tolist()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
