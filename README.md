# robin

**The avian quantum compass, on qubits.**

European robins find north with a compass that, according to the leading
physical model, runs on quantum spin dynamics: light creates a pair of
radicals in a protein (cryptochrome) in the bird's eye, their two electron
spins start out entangled in a *singlet* state, and the Earth's weak magnetic
field plus the magnetic fields of nearby atomic nuclei make the pair
oscillate between singlet and triplet.  How much of the pair is still singlet
when it recombines depends on the angle between the field and the molecule.
That angle-dependent *singlet yield* is the compass signal.

`robin` is a small, self-contained toolkit to

1. compute the radical-pair compass exactly on a classical computer
   (the reference answer),
2. turn the same physics into short quantum circuits whose measured bits give
   the singlet probability P_S(t), packed several to a circuit, and
3. compare what a real noisy quantum processor reports with the exact answer.

Status: **work in progress, built in public.**  The exact solver and the
circuits work and are tested; noisy-simulator studies and IBM hardware runs
come next.  Nothing here has run on quantum hardware yet.

## Why

Two reasons, in plain words.

* Spin dynamics of molecules is one of the natural jobs for quantum computers,
  and the radical-pair compass is a famous, tiny, biologically real example.
  It is small enough to check exactly, so it is an honest test of how faithfully
  today's processors reproduce dynamics that matter in biology.
* Noise on a quantum chip behaves like the spin relaxation that limits a real
  biological compass.  The same circuits let us ask how much decoherence the
  compass signal survives - on the chip and in the model.

Honest scope: with one to a few nuclei, a laptop solves this model exactly in
microseconds.  The quantum circuits here are not faster; they are a measured,
checkable benchmark and a starting point for larger spin systems.

## The model

Two electron spins S1, S2 (radicals 1 and 2) and spin-1/2 nuclei I_j, each
coupled to one electron, with energies in units of the electron Larmor
frequency of the applied field (omega = 1; for 50 microtesla, one time unit is
about 114 ns):

    H = omega * b . (S1 + S2) + sum_j S_e(j) . A_j . I_j

The pair starts in the singlet with unpolarised nuclei.  With recombination
rate k, the singlet yield is

    Phi_S(theta) = int k exp(-k t) P_S(t) dt

and the compass contrast is max - min of Phi_S over field angles.  The classic
toy model (one nucleus with an axial hyperfine tensor, a = 10, k = 0.1) gives
Phi_S = 0.500 with the field along the hyperfine axis and 0.262 perpendicular
to it: a contrast of 0.238.  An isotropic hyperfine coupling gives no compass
at all (contrast 0 to machine precision).

## Circuits

One copy of the experiment is a line of qubits `a - n - e1 - e2`:
a purification ancilla `a` entangled with the nucleus `n` (so the nucleus
alone is maximally mixed, like an unpolarised nucleus at body temperature),
and the two electrons, prepared as a singlet.  The spin propagator is applied
exactly (one unitary block on e1+n, a single-qubit rotation on e2) or by
Trotter steps; the singlet is then rotated to |11> and the two electron bits
are measured.  A one-nucleus copy compiles to at most 5 CX gates.

Three copies fit on a 12-qubit ring as three 4-qubit lines, so one circuit
gives three (angle, time) points.

## Usage

```python
import numpy as np
from robin import RadicalPair, Nucleus, singlet_yield, anisotropy
from robin.circuits import Point, packed_circuit, to_qasm2

pair = RadicalPair(nuclei=(Nucleus.axial(10.0),), k=0.1)
print(singlet_yield(pair, 0.0), singlet_yield(pair, np.pi / 2))  # 0.500, 0.262
delta, thetas, yields = anisotropy(pair)                           # 0.238

qc, clbits = packed_circuit(pair, [Point(0.0, 0.7), Point(np.pi/2, 0.7), Point(np.pi/4, 3.0)])
qasm = to_qasm2(qc)   # standard gates, ready for any backend
```

Install: `pip install "git+https://github.com/entropyquantum-cpu/robin"`
(needs numpy, scipy, qiskit; qiskit-aer for simulation tests).

## Results

So far (exact simulation only):

* exact solver: singlet yield formula agrees with direct numerical time
  integration of P_S(t) to 2e-4; isotropic coupling gives zero contrast.
* circuits: P_S(t) from the packed 12-qubit circuit matches the exact solver
  to 1e-10 (exact propagator) and 2e-3 (60 Trotter steps), statevector
  simulation.

Noisy-simulator and hardware numbers will be added here, each labelled with
where it was measured.

## License

Apache-2.0
