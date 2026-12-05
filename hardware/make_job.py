"""Write the hardware job file for the one-nucleus compass experiment.

8 circuits x 3 packed copies = 24 points: field along (theta=0) and across
(theta=90 deg) the hyperfine axis, 12 band-limited quadrature times each.
usage: python hardware/make_job.py [a] [k] [out.json]
"""
import json
import sys

import numpy as np

from robin import Nucleus, RadicalPair
from robin.experiment import CompassExperiment


def main():
    a = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    k = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    out = sys.argv[3] if len(sys.argv) > 3 else "hardware/compass_job.json"
    pair = RadicalPair(nuclei=(Nucleus.axial(a),), k=k)
    exp = CompassExperiment.build(pair, [0.0, np.pi / 2], n_times=12)
    job = {
        "model": {"a": a, "k": k, "omega": 1.0, "nuclei": "one axial nucleus on electron 1"},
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
    print(out, len(job["qasm"]), "circuits", [q.count("cx ") for q in job["qasm"]], "cx each")


if __name__ == "__main__":
    main()
