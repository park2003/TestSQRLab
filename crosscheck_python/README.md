# Python cross-check of the 1113 effective model

Independent of Julia. Needs `numpy` and `scipy`. These produced the "expected results" quoted in `1120_ionsim_check.ipynb`.

| Script | What it does |
| --- | --- |
| `engine.py` | Port of the 1113 engine (Strang split, exact noise step, exact ∂/∂β). `python3 engine.py` reproduces the 1113 benchmark tables. |
| `laser_check.py` | Replaces the ideal readout D(±iα) with a bichromatic sideband laser: exact e^{iηx} coupling (RWA), and the full time-dependent Hamiltonian with carrier and counter-rotating terms at inflated Ω/ν. |
| `tk_check.py` | Checks the T^(k) noise step and the Strang density matrix against a direct Lindblad solve, and compares with the 1104 Lie + Kraus scheme. |
| `signal_laser_check.py` | Replaces the ideal signal drive with a laser displacement (exact Lamb-Dicke coupling, RWA) and compares QCRB(α) with the ideal-signal engine. |
| `paper_lib.py` | Blueprint closed forms (Eqs. 1–15, including the new mixed-noise, squeezed weak-force series and dead-time results) and an up-to-date engine wrapper: exact Laguerre D(ξ), squeezed initial states, adaptive cutoff, 30 Strang steps per Γt, both quadrature frames. Used by `1226_paper_blueprint_verification.ipynb` (225 checks). |
| `readout_noise.py` | Lets the motional noise act during a finite-time readout of rate s·β (s = 1 is the 1104 timing). |

Run from this folder: `python3 laser_check.py` (about 1 min), `python3 readout_noise.py` (about 20 s).
