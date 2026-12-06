"""Score a hardware (or simulator) result for a compass job file.

usage: python hardware/analyze.py hardware/compass_exact_job.json result.json
result.json: {"counts": [ {bitstring: n, ...}, ... ]} in circuit order.
"""
import json
import sys

import numpy as np

from robin.experiment import depolarised_correction, fit_relaxation

sys.path.insert(0, "hardware")
from make_job import build  # noqa: E402


def main():
    job = json.load(open(sys.argv[1]))
    res = json.load(open(sys.argv[2]))
    cfg, pair, exp = build(job["config"])
    assert np.allclose(exp.quadrature.times, job["times"])
    ps = exp.ps_from_counts(res["counts"])
    n = len(job["times"])
    f = (np.mean([ps[i * n] for i in range(len(exp.thetas))]) - 0.25) / 0.75
    out = {"config": job["config"], "raw": exp.score(ps), "t0_f": f,
           "corrected_t0": exp.score(depolarised_correction(ps, f)),
           "relaxation_fit": fit_relaxation(exp, ps),
           "ps": ps.tolist(), "exact_ps": exp.exact_ps().tolist()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
