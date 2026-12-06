"""Write hardware job files for the compass experiments.

usage:
  python hardware/make_job.py exact   [out.json]   one axial nucleus, a=10, k=1, exact propagators
  python hardware/make_job.py stepped [out.json]   same points, propagator split in t/0.45 steps
  python hardware/make_job.py two     [out.json]   two nuclei (a=6 axial on radical 1, (0.2,0.2,1) on radical 2), exact, 2 copies/circuit

Each job: field along (theta=0) and across (theta=90 deg) the main hyperfine
axis at the band-limited quadrature times, packed into 8 circuits of 12 qubits.
"""
import json
import sys

import numpy as np

from robin import Nucleus, RadicalPair
from robin.experiment import CompassExperiment

CONFIGS = {
    "exact": dict(nuclei=[("axial", 10.0, 0)], k=1.0, n_times=12, method="exact", step_dt=None),
    "stepped": dict(nuclei=[("axial", 10.0, 0)], k=1.0, n_times=12, method="stepped", step_dt=0.45),
    # two nuclei need 6-qubit copies (2 per circuit -> 8 times per angle); couplings kept
    # small enough that 8 samples still give the yield to ~0.01 (kernel error bound 0.016)
    "two": dict(nuclei=[("axial", 6.0, 0), ("diag", (0.2, 0.2, 1.0), 1)], k=1.0, n_times=8, method="exact", step_dt=None),
}


def make_pair(spec, k):
    nuclei = []
    for kind, val, e in spec:
        nuclei.append(Nucleus.axial(val, e) if kind == "axial" else Nucleus.from_diag(*val, electron=e))
    return RadicalPair(nuclei=tuple(nuclei), k=k)


def build(name):
    cfg = CONFIGS[name]
    pair = make_pair(cfg["nuclei"], cfg["k"])
    exp = CompassExperiment.build(pair, [0.0, np.pi / 2], n_times=cfg["n_times"],
                                  method=cfg["method"], step_dt=cfg["step_dt"])
    return cfg, pair, exp


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "exact"
    out = sys.argv[2] if len(sys.argv) > 2 else f"hardware/compass_{name}_job.json"
    cfg, pair, exp = build(name)
    job = {
        "config": name,
        "model": {"nuclei": cfg["nuclei"], "k": cfg["k"], "omega": 1.0},
        "method": cfg["method"], "step_dt": cfg["step_dt"],
        "thetas": exp.thetas,
        "times": exp.quadrature.times.tolist(),
        "weights": exp.quadrature.weights.tolist(),
        "points": [[p.theta, p.t] for p in exp.points],
        "exact_ps": exp.exact_ps().tolist(),
        "exact_yields": exp.exact_yields().tolist(),
        "qasm": exp.qasm(),
    }
    with open(out, "w") as f:
        json.dump(job, f, indent=1)
    print(out, len(job["qasm"]), "circuits", [q.count("cx ") for q in job["qasm"]], "cx each",
          "exact yields", np.round(job["exact_yields"], 4), "kernel err", round(exp.quadrature.max_kernel_error, 4))


if __name__ == "__main__":
    main()
