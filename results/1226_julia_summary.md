# 1226 — Julia port, independent checks and new simulations for `reorder.tex`

Branch `linux`. All runs use the project environment (`julia --project -t 4`). Engine settings throughout: 30 Strang steps per
unit Γt (at least 64), adaptive cutoff (top-3 population < 1e-10), exact Laguerre D(ξ), refined readout α.

| Notebook | Content | Run time |
|---|---|---|
| `1226_paper_blueprint_verification_julia.ipynb` | Part 1: Julia port of the 225 checks | 75 s |
| `1226_master_equation_checks.ipynb` | Part 2: QuantumOptics `timeevolution.master` | 20 s |
| `1226_ionsim_readout_and_trap.ipynb` | Part 3: IonSim finite SDF pulse, trap mapping | 51 min |
| `1226_extra_simulations.ipynb` | Part 4: four new engine studies | 6 min |
| `1226_julia_paper_figures.ipynb` | Clean PDFs of the four Julia PNG figures | 5.5 min |

Library: `src/PaperLib.jl` (every closed form of `crosscheck_python/paper_lib.py`) on top of `src/engine_1127.jl` (the 1113/1127/1125
engine functions copied verbatim: `qcrb_theory`, `propagate`, `q_engine`, `displace_exact`, `qcrb_small`, `m_cross_general`,
`m_opt_general`, …; no second engine). `round_plan_dead` extends `round_plan` with dead time and a finite-signal engine column.
There is no Jupyter installation on this machine, so the notebooks are executed by `julia_tools/nbrun.jl` from the percent-format
sources `julia_tools/1226_*_cells.jl` (outputs and figures embedded, nbformat 4.5, Julia kernel).

---

## Part 1 — Julia port: pass/fail per equation

225 / 225 Julia checks pass, with the same checks, tolerances and per-equation counts as the Python notebook
(`data/1226/julia_checks.csv`).

| Eq. | checks | Julia | Python | | Eq. | checks | Julia | Python |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 23 | pass | pass | | 9 | 12 | pass | pass |
| 0.3 | 6 | pass | pass | | 10 | 3 | pass | pass |
| 1 | 4 | pass | pass | | 11 | 12 | pass | pass |
| 2 | 2 | pass | pass | | 11b | 11 | pass | pass |
| 3 | 6 | pass | pass | | 12 | 10 | pass | pass |
| 4 | 19 | pass | pass | | 13 | 22 | pass | pass |
| 5 | 4 | pass | pass | | 14 | 16 | pass | pass |
| 6 | 8 | pass | pass | | 14b | 12 | pass | pass |
| 7 | 17 | pass | pass | | 14c | 15 | pass | pass |
| 8 | 10 | pass | pass | | 15 | 13 | pass | pass |

### Python vs Julia values (`data/1226/python_vs_julia.csv`, `julia_tools/compare_checks.jl`)

Rule: flag |Julia − Python| > 1e-6 (relative for relative checks), allowing for half a unit in the 6th digit that Python
prints. Strang-residual checks are exempt up to 2.3e-5.

- 223 / 225 values agree within the rule. No check needed the Strang exemption, and the pass/fail verdict is the same in all 225.
  The largest relative difference among the agreeing checks is 4.8e-6 (#211, Eq. 14c), which is within Python's 6-digit print
  rounding.
- **2 flagged:** #82 and #83, the Eq. 7 floor at Γt = 50 (n = 0 and n = 3). Python prints 0.169894; Julia gives 0.16989261,
  a relative difference of 8.2e-6. The exact value is e/16/(1 − e^{−G/2})² = 0.16989261428313726, and Julia matches it to
  1e-16. The difference comes from Python: `scipy.optimize.brentq` stops at its default absolute tolerance `xtol = 2e-12`,
  but the root here is y = 1/γ_eff = 1.7e-22.
  *Suggested Python fix:* pass `xtol=1e-300` (or `rtol` only) in `paper_lib.readout_roots`. This is a numerical issue, not a
  physics difference.

---

## Part 2 — QuantumOptics master-equation checks (`data/1226/master_equation_checks.csv`)

Method: Eq. 1 is solved with `timeevolution.master`, using the drive Hamiltonian plus the jump operators √Γc a, √Γh a† and
√Γφ n (reltol 1e-11, abstol 1e-13). ∂ρ/∂b is taken by central difference, then the explicit SDF split and the 2×2 QFI are
applied. 18 / 18 points pass; the largest deviation from the engine is 5.9e-5. QuantumOptics agrees with the closed forms
to ≤ 7e-8, so the engine–QO differences are the engine's own Strang splitting error (about 2e-5).

| Eq. | point | engine | QuantumOptics | rel. dev. | tol |
|---|---|---|---|---|---|
| 6 | squeezed n=1, cooling + heating | 1.386094 | 1.386094 | 4.5e-7 | 1e-4 |
| 6 | squeezed n=3, hot bath | 1.6504 | 1.6504 | 3.8e-8 | 1e-4 |
| 6 | squeezed n=2, heating, b = 1 | 2.362772 | 2.362771 | 4.5e-7 | 1e-4 |
| 14 | n = 0, 1, 3 at Γφt = 0.5, 1, 3 | 0.86806 / 0.60526 / 0.95577 | — | 1.3e-6 / 5.1e-6 / 2.3e-5 | 1e-4 |
| 14b | n = 0, 1, 3, mixed noise | 0.95457 / 2.26602 / 17.85497 | — | 2.5e-6 / 7.3e-6 / 3.2e-5 | 1e-4 |
| 14c | squeezed vacuum sinh²r = 1, Γφt = 0.4, 1, 2 | 0.96356 / 2.03576 / 3.87058 | — | 5.9e-6 / 1.5e-5 / 3.2e-5 | 1e-4 |
| 15 | X = 30, b = 1, n = 5 | 27.11435 | 27.11400 | 1.3e-5 | 1e-3 |
| 15 | X = 100, b = 0.3 / 1, n = 0 | 1107.265 / 261.0979 | 1107.267 / 261.1073 | 2.4e-6 / 3.6e-5 | 1e-3 |
| General (Table I) | n = 1, b = 0.8, Γφt = 2 | 1.148223 | 1.148156 | 5.9e-5 | 1e-4 |
| General | 1104 point, n = 1, b = 2 | 5.07426 | 5.07415 | 2.3e-5 | 1e-4 |
| General | squeezed n=1, r=0.3, all three noises | 3.278661 | 3.278631 | 9.2e-6 | 1e-4 |

Side result: the Eq. 15 closed form is off by +6.2% at X = 30, −2.5% at X = 100 / b = 0.3, and −5.2% at X = 100 / b = 1.
These values match its stated validity condition (X ≫ 4b²(n+1)).
*Paper:* one sentence after Eq. 15 quoting these numbers.

The P8 figure adds 60 more QuantumOptics points (5 rows × 12 columns of the 1121 maps, n = 0…5 at each). They give the same
best Fock state n* as the engine at all 60 points, with the worst minimum-QCRB difference 6.8e-4 (the old figure's criterion
was 1e-2).

---

## Part 3 — Realistic readout and trap (IonSim, 40Ca+, settings as in 1120)

Setup: η = 0.0497, ν/2π = 1.9 MHz, the S1/2(−1/2) ↔ D5/2(−5/2) transition at 729 nm, t_sig = 1 ms. The calibration from 1120
is reproduced: |⟨a⟩|/α = 0.9987 against e^{−η²/2} = 0.9988. The force acts during the pulse as H_F = κ i(a† − a) with
κ = b/t_sig. Variants:
- **A:** RWA, Lamb–Dicke order 1, with the force;
- **B:** full laser model (no RWA cutoff, Lamb–Dicke order 3), with the force;
- **C:** B without the force;
- **D:** B plus the 1104 motional noise during the pulse.

Data: `data/1226/ionsim_finite_sdf.csv` and `ionsim_finite_sdf_windows.csv`. Figure: `new_finite_sdf_pulse.pdf`.

### 3.1 Approach to the ideal split (relative QCRB error, full model B)

| τ (μs) | 2 | 5 | 10 | 20 | 50 | 100 | 1000 |
|---|---|---|---|---|---|---|---|
| Eq. 2 (n=2, r=0.3, b=0.7) | +78% | +20% | +0.45% | −2.2% | −5.9% | −11.2% | −61% |
| Eq. 6 (n=1, r=0.3, b=0.5) | +9.0% | −0.21% | −1.07% | −2.1% | −5.2% | −9.9% | −58% |
| Eq. 14 (n=1, b → 0) | +1016% | +56% | +1.5% | −2.5% | −6.2% | −11.8% | −63% |

There are two separate effects:
1. **Long pulses: the force keeps acting during the pulse.** This lowers the QCRB by about 1.1 × τ/t_sig. It is the same in
   the RWA model (A) and the full model (B), and it vanishes when the force is switched off (C stays within 0.2% of the
   Debye–Waller offset for τ ≥ 20 μs). The instantaneous-split value is therefore a conservative bound.
2. **Short pulses (τ ≲ 10 μs, Ω/ν ≳ 0.1–1.6): off-resonant carrier excitation** raises the QCRB steeply.

**Pulse length for an error below 1% (t_sig = 1 ms):**
- Eq. 2: 8.6–14.1 μs;
- Eq. 6: 3.4–9.7 μs;
- Eq. 14: no robust window in the full model. The error goes from +1.5% at 10 μs to −2.5% at 20 μs, so it is below 1% only
  where the two effects cancel.
- In the RWA model, all three cases are within 1% for τ ≤ 6–10 μs (τ/t_sig ≤ 0.6–1%).

In short, the ideal split is accurate to 1% for τ ≈ 0.5–1% of t_sig, as long as Ω/ν stays below about 0.1.

### 3.2 Motional noise during the pulse (1104 rates; extra error D/B − 1)

The extra error grows linearly in τ, by about 0.2% per 10 μs: +0.2–0.35% at 10 μs, +2–3.4% at 100 μs and +21–31% at
1 ms. At the 1%-accurate pulse length (about 10 μs) the extra error is 0.2–0.35%.

*Paper:* in the outlook on finite-duration SDF, say that "a 10 μs bichromatic pulse (τ/t_sig = 1%) reproduces the
instantaneous-split QCRB to 1%. Motional noise during the pulse adds 0.3%. Longer pulses only lower the bound, because the
force keeps acting."

### 3.3 Trap mapping (Γφ, Γc, Γh) = (365, 50, 10) s⁻¹, t_d = 1 ms (`data/1226/trap_mapping.csv`)

From the Eq. 12 continuous optimum (Γ_L = 405 s⁻¹, d = 0.405): x* = 2.936, so t_sig* = 7.25 ms. Repetition first helps at
Y×(d) = 4.75, i.e. T× = 11.7 ms.

| T_tot | method | best n | m_opt | t_sig (ms) | Var(M_tot) | 1 round | gain |
|---|---|---|---|---|---|---|---|
| 20 ms | Eq. 12 (vacuum leaky law) | 0 | 2 | 9.00 | 7.93 | 11.64 | 1.47 |
| 20 ms | Eqs. 11/13 closed form (all three noises) | 0 | 3 | 5.67 | 8.78 | 14.74 | 1.68 |
| 20 ms | engine, finite signal M = 0.3 | 0 | 3 | 5.67 | 8.78 | 14.10 | 1.61 |
| 50 ms | Eq. 12 | 0 | 6 | 7.33 | 19.41 | 69.67 | 3.59 |
| 50 ms | closed form | 0 | 7 | 6.14 | 21.79 | 99.60 | 4.57 |
| 50 ms | engine M = 0.3 | 0 | 7 | 6.14 | 21.79 | 95.84 | 4.40 |
| 200 ms | Eq. 12 | 0 | 24 | 7.33 | 77.63 | 1115 | 14.4 |
| 200 ms | closed form | 0 | 26 | 6.69 | 86.99 | 1672 | 19.2 |
| 200 ms | engine M = 0.3 | 0 | 26 | 6.69 | 86.99 | 1665 | 19.1 |

- **The vacuum is the best state at every budget.** For n = 1…5, Var(M_tot) is 1.2–2.7 times larger, because heating and
  dephasing remove the Fock-state advantage at x* ≈ 3.
- **The engine at finite signal matches the closed form.** For M = 0.3 and 1.0 it gives the same m_opt and the same
  Var(M_tot) to 4 digits; only the single-round value moves, by up to 5%.
- **Eq. 12 underestimates Var by about 11%** and gives 1–2 fewer rounds, because it leaves out the heating diffusion.
- With no dead time and n = 4 or 5, m_opt reaches the scan limit of 200 rounds (see the CSV).

*Paper:* add a "trap numbers" paragraph or table after Eq. 13 with: t_sig* = 7.3 ms; T× = 12 ms; 3, 7 and 26 rounds for
T = 20, 50 and 200 ms; gains of 1.7, 4.6 and 19.

---

## Part 4 — New simulations (engine)

### 4.1 Dead time with Fock states under cooling (`p4_dead_time_fock.csv`, `new_dead_time_fock.pdf`)

Uses the exact Eq. 6 (exact for cooling at any signal). The n = 0 numerics reproduce Eq. 12 to 1e-7 (x*), 6e-16 (floor) and
1e-14 (Y×). Engine spot checks at x*(d = 1), b = 0.3 agree to 2.3e-5 (the Strang residual).

| d = Γt_d | x*: n = 0 / 1 / 3 / 5 | Y×: n = 0 / 1 / 3 / 5 | Var floor / Y: n = 0 / 1 / 3 / 5 |
|---|---|---|---|
| 0 | 2.51 / 3.35 / 4.07 / 4.49 | 3.53 / 0.40* / 0.13* / 0.08* | 0.834 / 0.923 / 1.010 / 1.063 |
| 0.5 | 3.02 / 3.67 / 4.31 / 4.69 | 5.01 / 5.99 / 6.97 / 7.57 | 0.985 / 1.055 / 1.131 / 1.179 |
| 1 | 3.36 / 3.92 / 4.50 / 4.85 | 6.27 / 7.15 / 8.07 / 8.64 | 1.119 / 1.178 / 1.246 / 1.291 |
| 2 | 3.85 / 4.30 / 4.81 / 5.13 | 8.57 / 9.33 / 10.18 / 10.72 | 1.362 / 1.409 / 1.467 / 1.506 |
| 5 | 4.75 / 5.06 / 5.45 / 5.71 | 14.84 / 15.51 / 16.30 / 16.81 | 2.014 / 2.044 / 2.086 / 2.117 |

\* *Re-entrant window at d = 0.* Under cooling, the optimal readout of a Fock state jumps between Laguerre branches (for
n = 1, from α ≈ 1.0 to α ≈ 0.3 near x ≈ 0.5). So two rounds beat one for Y in 0.40–0.60 (n = 1), 0.13–0.15 (n = 3) and
0.08–0.13 (n = 5); one round wins again until Y = 4.74, 5.83 and 6.46 respectively. Any dead time d ≥ 0.25 removes the
window.

Findings:
- Fock states push x* and Y× up by roughly 0.5–2, so they need longer rounds and larger budgets before repetition helps.
- Their absolute variance floor (floor × QCRB₀(n)) is always larger than the vacuum's.

*Paper:* add one sentence after Eq. 12 saying that under cooling the vacuum remains optimal with dead time, and that
x*(d) and Y×(d) grow with n (quote the d = 1 row). Mention the d = 0 re-entrance in a footnote.

### 4.2 Best n per protocol, optimal division under dephasing + cooling (`p4_best_n_division.csv`, `new_best_n_division_map.pdf`)

Grid: Γφ T in [0.1, 100], Γc T in [0.01, 10], no heating. Each protocol picks its own best n ≤ 5 at every m.
- **b → 0 (Eq. 14b, 24 × 24 grid):** a Fock state (n ≥ 1) is best at m_opt on 368 / 576 points, wherever cooling per round
  is weak compared with dephasing. The best-n boundary roughly follows Γc T ∝ Γφ T for Γφ T > 2. Below about Γφ T ≈ 2,
  where m_opt = 1, it is a horizontal band: n = 5 for Γc T ≲ 0.02 and n = 0 for Γc T ≳ 0.25.
- **Finite total signal M = 0.1 and 0.3 (engine, 14 × 14 grid):** the same pattern; n ≥ 1 is best on 120 / 196 points.
  m_opt changes from its b → 0 value at only 1 point (M = 0.1) and 2 points (M = 0.3).

*Paper:* add the best-n panel next to the R2 map, noting that "letting each protocol choose its Fock state does not move
m_opt, and the b → 0 map holds at M ≤ 0.3".

### 4.3 Squeezed states under dephasing (`p4_squeezed_dephasing_series.csv`, `p4_squeezed_engine_spots.csv`, `new_squeezed_dephasing_best.pdf`)

Exact Eq. 14c series for Ŝ(r)|n⟩, with n ≤ 5 and r ≤ 1.2:

| Γφt | 0.01 | 0.03 | 0.1 | 0.2 | ≥ 0.29 |
|---|---|---|---|---|---|
| best state | n = 5, r = 0.8 | n = 5, r = 0.5 | n = 5, r = 0.2 | n = 5, r = 0.1 | n = 5, r = 0 |
| gain over best Fock | 2.86 | 1.79 | 1.15 | 1.02 | 1 |

- **Squeezing only helps for Γφt ≲ 0.2.** Above that, the plain Fock state n = 5 is best. n = 5 is the top of the allowed
  range, so a higher n would do slightly better.
- **The best state does not change the optimal division.** For a dephasing budget Y = Γφ T, m_opt is 1 for Y ≤ 2 and 2 at
  Y = 4, the same as for Fock-only states and as the leaky law.
- **Engine at finite b:** at b = 1e-4 it matches the series to ≤ 6e-6. Finite b raises the QCRB: at b = 0.1 by 4e-4 to
  1.4%, at b = 0.3 by 0.4% to 13.5%, growing with Γφt.

*Paper:* add one sentence after Eq. 14c saying that "the best squeezing r* falls from 0.8 at Γφt = 0.01 to 0 at Γφt ≈ 0.3,
and squeezing never changes the optimal number of rounds".

### 4.4 Strong dephasing, old Table IV with the best n ≤ 5 per protocol (`p4_strong_dephasing_R.csv`, `new_strong_dephasing_R.pdf`)

| row | R(m), engine (Eq. 15) | best n in B |
|---|---|---|
| X = 300, b = 0.3 | m = 2, 3, 5, 8, 12, 18: 1.746, 2.461, 3.714, 5.170, 6.466, 7.417 (1.730 … 7.277) | 5 at every m |
| X = 300, b = 1 | m = 2: 1.220 (1.207); m = 4: 1.019; m = 5: 0.955; m = 18: 0.602 (0.595) | 5 → 4 → 3 → 2 → 1 |
| X = 100, b = 1 | m = 2: 0.773 (0.783); m = 5: 0.576 (0.581) | 5 (m = 1) → 2 → 1 |

- **The engine reproduces the old table exactly:** 1.75, 2.46, 3.71, 5.17, 6.47, 7.42; R = 1.22 at m = 2; R < 1 from m = 5
  (X = 300, b = 1) and from m = 2 (X = 100, b = 1).
- **Eq. 15 stays within 1–2% of the engine** in all three rows and picks the same n* in every case. Protocol A always uses
  n = 5.

*Paper:* in the strong-dephasing table, state that every entry uses the best n ≤ 5 per protocol, and that Eq. 15 matches
the engine to 2%.

---

## Figures (`plots/1226/paper/`)

- **Moved:** the 13 Python figures that were in `paper/` are now in `plots/1226/paper_python/`. There are 13 files, not 12,
  because `eq11b_*` is the 13th. `crosscheck_python/build_1226_notebook.py` and the Python notebook now write to
  `paper_python/`, so rerunning them will not overwrite the Julia files.
- **Julia versions under the same names:** `eq03_attainability.pdf` … `eq15_strong_validity.pdf`.
- **Redrawn Julia PNGs:**
  - `julia_R1_crossover_budget.pdf`: the engine confirms m×(x) in 24 / 24 cases.
  - `julia_P4_contrast_fom.pdf`.
  - `julia_T4_finite_signal.pdf`: 2 × 2 layout. The engine R_max is within 4% of the draft's Table IV (exact for 2 of the
    12 entries). The draft scanned m on a coarse grid, so its m* differs from the true integer maximum by up to 5
    (row 1, n = 0: 35 vs 40).
  - `julia_P8_master_validation.pdf`.
- **New figures:**
  - `new_master_equation_check.pdf` (Part 2);
  - `new_finite_sdf_pulse.pdf` (Part 3);
  - `new_dead_time_fock.pdf`, `new_best_n_division_map.pdf`, `new_squeezed_dephasing_best.pdf`, `new_strong_dephasing_R.pdf`
    (Part 4).
- **Style:** vector PDF without creation dates (reruns give byte-stable files), no titles, (a)/(b) panel labels, one palette,
  STIX fonts at 8 pt. Sized at 3.4 in (single panel) and 6.9 in (two panels), so they read at 0.6× and 0.95× linewidth.
- **Redrawing:** the four `julia_*` figures can be redrawn from `data/1226/fig_*.csv` alone (last cell of
  `1226_julia_paper_figures.ipynb`). The raw data behind the Part 2–4 figures is in `data/1226/*.csv`, but their plotting
  cells still use the in-memory results, so redrawing those means rerunning the notebook (6 min for Part 4, 51 min for Part 3).

## Notes on the engine changes made during this work

- **Starting cutoff.** `choose_d` in PaperLib now caps paper_lib's starting cutoff:
  - the drive term is limited to mean + 6σ of the displaced Fock state;
  - the thermal term counts the quanta the bath adds during one window, Γh(1 − e^{−K})/K with K = Γc − Γh, instead of a
    steady state that diverges for a balanced bath.

  The old rule gave d = 400–500 at b = 3 and d ≈ 200 for a balanced hot bath, where d = 40–115 already holds the state to
  1e-10. With 4 threads this ran the machine out of memory. The adaptive loop still grows d until the tail is < 1e-10. Part 1
  (225/225, same Python comparison) and Part 2 (18/18, same values to all printed digits) were rerun after the change.
- **Readout caches** are emptied when they would exceed `PAPERLIB_RO_CAP_MB` (default 700 MB).
