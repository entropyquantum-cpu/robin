"""Multi-channel noise fits (robin.noise.fit_noise) to the stepped FakeKingston results (noisy SIM, not hardware).

usage: python benchmarks/noise_fit_stepped.py  -> benchmarks/results/noise_fits.json
"""
import json, numpy as np
from robin import Nucleus, RadicalPair
from robin.experiment import CompassExperiment
from robin.noise import fit_noise
pair = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=1.0)
th=[0.0, np.pi/2]
out={}
for fn in ["fakekingston_a10_k1_stepped0.45.json","fakekingston_a10_k1_stepped0.20.json"]:
    d=json.load(open("benchmarks/results/"+fn))
    exp = CompassExperiment.build(pair, th, d["n_times"])
    times = exp.quadrature.times
    ps=np.array(d["ps"])
    print(fn, "measured contrast", round(d["raw"]["contrast"],4), "exact", round(d["raw"]["exact_contrast"],4), "old relax fit", {k:(round(v,4) if isinstance(v,float) else v) for k,v in d["relaxation_fit"].items() if k!="model_yields"})
    res={}
    for name,ch,ff in [("relax",["electron_relax"],False),("relax+f",["electron_relax"],True),("relax+nuc+f",["electron_relax","nuclear_depol"],True),("deph+flip+nuc+f",["electron_dephase","electron_flip","nuclear_depol"],True)]:
        r=fit_noise(pair, th, times, ps, ch, ff)
        res[name]=r
        print("  ",name, {c:round(v,4) for c,v in r["rates"].items()}, "f",round(r["f"],4),"rms",round(r["rms"],4),"model contrast",round(r["model_contrast"],4))
    out[fn]=res
json.dump(out, open("benchmarks/results/noise_fits.json","w"), indent=1)
