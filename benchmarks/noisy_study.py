"""Noisy-simulator study of the compass experiment (NOT hardware).

Each circuit is transpiled separately at optimisation level 3 for a fake
IBM backend (real device noise model), scheduled ALAP so idle qubits decay,
and simulated with qiskit-aer.  Prints P_S error, yields and compass contrast
raw and with the depolarised-pair correction.

usage: python benchmarks/noisy_study.py [a] [k] [n_times] [backend] [shots] [step_dt]
(step_dt given -> method "stepped": exact propagator split into t/step_dt steps,
so noise grows with t; a relaxation rate is fitted to the noisy data)
"""
import json
import sys
import time

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator

from robin import Nucleus, RadicalPair
from robin.experiment import CompassExperiment, depolarised_correction, fit_relaxation


def main():
    a = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    k = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    n_times = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    backend_name = sys.argv[4] if len(sys.argv) > 4 else "FakeKingston"
    shots = int(sys.argv[5]) if len(sys.argv) > 5 else 4096
    step_dt = float(sys.argv[6]) if len(sys.argv) > 6 else None
    from qiskit_ibm_runtime import fake_provider

    backend = getattr(fake_provider, backend_name)()
    sim = AerSimulator.from_backend(backend)
    pair = RadicalPair(nuclei=(Nucleus.axial(a),), k=k)
    method = "stepped" if step_dt else "exact"
    exp = CompassExperiment.build(pair, [0.0, np.pi / 2], n_times, method=method, step_dt=step_dt)
    circs = [qc for qc, _ in exp.circuits()]
    t0 = time.time()
    tqcs = [transpile(qc, backend, optimization_level=3, scheduling_method="alap", seed_transpiler=1) for qc in circs]
    info = []
    for t in tqcs:
        lay = t.layout.final_index_layout()[: t.num_qubits] if t.layout else None
        info.append({"cz": t.count_ops().get("cz", 0), "depth": t.depth(), "qubits": sorted(set(lay[:12])) if lay else None})
    res = sim.run(tqcs, shots=shots, seed_simulator=7).result()
    counts = [res.get_counts(i) for i in range(len(tqcs))]
    ps = exp.ps_from_counts(counts)
    ex = exp.exact_ps()
    raw = exp.score(ps)
    # depolarised correction with f fitted from the t=0 points (ideal 1)
    n = n_times
    f0 = np.mean([ps[i * n] for i in range(len(exp.thetas))])
    f = (f0 - 0.25) / 0.75
    cor = exp.score(depolarised_correction(ps, f))
    # least-squares global f (uses exact values - diagnostic only)
    f_ls = float(np.dot(ex - 0.25, ps - 0.25) / np.dot(ex - 0.25, ex - 0.25))
    out = {
        "backend": backend_name, "a": a, "k": k, "n_times": n_times, "shots": shots,
        "method": method, "step_dt": step_dt, "relaxation_fit": fit_relaxation(exp, ps),
        "circuits": info, "sim_seconds": round(time.time() - t0, 1),
        "raw": raw, "t0_f": f, "corrected_t0": cor, "diagnostic_f_ls": f_ls,
        "ps": ps.tolist(), "exact_ps": ex.tolist(),
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
