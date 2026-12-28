# 1227 — published trap parameters: state choice, scheduling, closed-form validity

Notebook `1227_experiment_map.ipynb` (source `julia_tools/1227_experiments_cells.jl`), engine `src/PaperLib.jl` +
`src/engine_1127.jl` (no new engine). Raw data in `data/1227/`, figures in `plots/1227/paper/` (vector PDF) and
`plots/1227/julia/` (PNG previews). Full run 2026-12-28 02:56–03:49 (`julia --project -t 4`); the 3,617 Q1 engine values
were computed in the 00:06 run and reloaded from `data/1227/q1_state_values.csv` (full precision) after an
out-of-memory stop. Nothing else was reused.

## Parameters (`data/1227/experiments.csv`)

Exponential motional dephasing Γφ = 2/T2, heating as a hot bath Γc = Γh = γ, so Γ_L = Γφ + Γc − Γh.
Natural round t_nat = x*/Γ_L with x* = 2.513.

| | source | γ (s⁻¹) | T2 | Γφ (s⁻¹) | (Γc, Γh) (s⁻¹) | Γ_L (s⁻¹) | t_nat |
|---|---|---|---|---|---|---|---|
| E1 | arXiv:2412.04865 | 0.2 | 50 ms | 40.0 | (0.2, 0.2) | 40.0 | 62.82 ms |
| E2 | arXiv:2203.13271 (single ion) | 27 | 101.9 ms | 19.63 | (27, 27) | 19.63 | 128.03 ms |
| E3 | arXiv:2411.04765 (rocking mode) | 0 | 1.55 ms | 1290.3 | (0, 0) | 1290.3 | 1.947 ms |
| E4 | draft parameter set | — | — | 365 | (50, 10) | 405 | 6.205 ms |
| E5 | placeholders | — | — | — | — | — | — |

E5 has empty rows for T2, γ, t_cool, t_π, t_det and n̄0. To include it, fill in the `E5` NamedTuple in the
parameters cell and rerun; every table and figure then picks it up. Schedules scanned (Q2):
t_cool ∈ {0.5, 2} ms, t_π ∈ {10, 50} μs, t_det ∈ {0.3, 1} ms (8 combinations); reference schedule (0.5 ms, 10 μs, 0.3 ms).

## Checks: closed form vs engine (`data/1227/checks.csv`)

**PASS: 40 / 40 checks within 5e-5.**

| group | what | checks | max rel. diff |
|---|---|---|---|
| Eq. 6 | Γφ = 0, squeezed Fock, b → 0 vs engine | 3 | 1.7e-9 |
| Eq. 14b | Fock, mixed noise vs engine | 4 | 2.3e-5 (Strang residual) |
| Eq. 14c | squeezed series vs Eq. 14 and vs engine | 11 | 2.9e-5 |
| mixture | imperfect preparation Σ p_k L_k (new closed form) vs engine | 4 | 2.0e-5 |
| Gaussian | quasi-static noise formula vs dense Lindblad (fixed δ, 120-node Gauss–Hermite average, s → 0 limit) | 10 | 6.2e-7 |
| Eq. 12 | E3 vacuum schedule, closed form vs direct optimisation | 8 | 6.7e-16 |

Other internal checks:
- **Q1 local search:** the search for N̄ ≥ 5 finds the same best squeezed state as a full search at all 286 test points (N̄ ≤ 2); worst QCRB ratio 1.0000.
- **Q2 tables:** interpolated vs exact Var(M_tot) at the optima agree within 2.3e-5.

## Q1 — state at equal energy (`q1_equal_energy_map.csv`, `q1_state_values.csv`, `q1_crossovers.csv`, `q1_experiments.csv`)

Grid: Γφt ∈ {0} ∪ [1e-3, 10] (13 log points), γt ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}. Candidates: every S(r)|n⟩ with
⟨n⟩ ≤ N̄, n ≤ 10. Values come from Eq. 6 (Γφ = 0), Eq. 14c (γ = 0), Eq. 14b (Fock) and the engine (squeezed with
heating and dephasing) at b = 1e-4 and b = 0.3.

**Gain of the best state over the best Fock state, weak force (b → 0):**

| N̄ | Γφt = 0, γ = 0 (Eq. 6) | Γφt = 1e-3, γ = 0 | Γφt = 1e-3, γt = 0.1 | Γφt = 1e-3, γt = 1 | cells where squeezing wins |
|---|---|---|---|---|---|
| 1 | 3.21 | 3.11 | 2.93 | 1.38 | 53 / 84 |
| 2 | 4.31 | 3.95 | 3.56 | 1.42 | 54 / 84 |
| 5 | 6.90 | 4.88 | 4.14 | 1.45 | 54 / 84 |
| 10 | 10.31 | 6.00 | 4.23 | 1.45 | 54 / 84 |

- Squeezed vacuum wins at the smallest dephasing. Squeezed Fock states take over at intermediate dephasing: from Γφt ≈ 0.002 (N̄ = 10) or ≈ 0.01 (N̄ = 2) up to Γφt ≈ 0.1–0.2, with gains 1.06–6.0. At Γφt ≥ 0.2–0.5 the best Fock state wins.
- At γt ≥ 0.3 with Γφt ≥ 1, the vacuum is best.
- Finite signal barely moves this: at b = 0.3 the best state differs from b → 0 at 14 of 336 cells, always between neighbouring states, with gains changing by < 0.11%.

**Equal-energy crossover Γφt (Fock |N̄⟩ overtakes squeezed vacuum sinh²r = N̄):**

| N̄ | γ = 0 (exact root) | γt = 0.01 | 0.03 | 0.1 | 0.3 | 1 | best Fock vs best squeezed, γ = 0 |
|---|---|---|---|---|---|---|---|
| 1 | 0.1107 | 0.116 | 0.131 | 0.229 | — | — | 0.122 |
| 2 | 0.05795 | 0.065 | 0.086 | 0.283 | 0.844 | — | 0.186 |
| 5 | 0.02236 | 0.032 | 0.070 | 0.247 | 0.463 | — | 0.154 |
| 10 | 0.01025 | 0.046 | 0.096 | 0.193 | 0.357 | 0.739 | 0.125 |

The γ = 0 crossover falls roughly as 1/N̄. The squeezed vacuum's dephasing penalty grows with its energy, while the
Fock penalty is almost flat. Heating moves every crossover to larger Γφt. "—" means |N̄⟩ never beats the squeezed
vacuum on the grid. For "best Fock vs best squeezed" at γt ≥ 0.1 the crossover is the same for every N̄
(0.452, 0.584, 0.525 for γt = 0.1, 0.3, 1), because the best states there have low energy.

**Experiments at their natural round:** Γφt = 2.51 for E1–E3 and 2.26 for E4, which is far into the Fock region.
Squeezing gives no gain (1.000) for every N̄, at b → 0 and at b = 0.3.

| | best state (N̄ = 1 / 2 / 5 / 10) | notes |
|---|---|---|
| E1 | \|1⟩ / \|2⟩ / \|4⟩ / \|4⟩ (b = 0.3: \|3⟩ for N̄ ≥ 5) | γt = 0.013 |
| E2 | vacuum for all N̄ | γt = 3.46, off the map (drawn at the top edge) |
| E3 | \|1⟩ / \|2⟩ / \|5⟩ / \|6⟩ | γ = 0 |
| E4 | vacuum for all N̄ | γt = 0.25 |

Placement: Sec. III, after Eq. 14c. The equal-energy map turns "squeezed or Fock?" into a single number, the
dephasing per round. It also shows that all four traps run their natural round in the Fock or vacuum region.
Figures: `new_equal_energy.pdf`, `new_experiment_map.pdf` (a).

## Q2 — scheduling with preparation cost (`q2_schedule.csv`, 384 rows; `q2_engine_checks.csv`)

Dead time t_d(n) = t_cool + n·t_π + t_det. Imperfect preparation: (1−ε_n)|n⟩⟨n| + ε_n·thermal(n̄ = 0.1), with
ε_n = 1 − F^n. Fock states use the exact mixture closed form. Squeezed states use engine component tables at b = 1e-4,
except E3 (γ = 0), which uses the exact 14c series. Squeezing time is not counted in t_d.

**Reference schedule, F = 1 (gain = Var(one best exposure) / Var(best plan)):**

| | T = 10 ms | 50 ms | 200 ms | 1000 ms | Eq. 12 m_opt (10/50/200/1000) |
|---|---|---|---|---|---|
| E1 | \|6⟩, m = 1 | \|5⟩, m = 1 | \|6⟩, m = 5, t* = 39.1 ms, gain 2.73 | \|6⟩, m = 25, t* = 39.1 ms, gain 25.0 | 1 / 1 / 3 / 15 |
| E2 | S(0.5)\|0⟩, m = 1 | S(0.25)\|0⟩, m = 2, gain 1.016 | S(0.25)\|0⟩, m = 6, gain 2.66 | S(0.25)\|0⟩, m = 31, t* = 31.5 ms, gain 45.8 | 1 / 1 / 2 / 8 |
| E3 | \|6⟩, m = 3, t* = 2.47 ms, gain 1.92 | \|6⟩, m = 14, gain 9.55 | \|6⟩, m = 57, gain 38.2 | \|6⟩, m = 285, t* = 2.65 ms, gain 191 | 3 / 14 / 57 / 288 |
| E4 | vacuum, m = 1 | vacuum, m = 7, t* = 6.34 ms, gain 4.71 | vacuum, m = 28, gain 19.8 | vacuum, m = 139, t* = 6.39 ms, gain 98.8 | 1 / 7 / 28 / 139 |

- **E3 and E4 (dephasing-dominated):** the optimal round stays close to t_nat (E3: 2.5–2.7 ms vs 1.95 ms; E4: 6.3–6.4 ms vs 6.2 ms). Eq. 12's m_opt matches the full optimisation within 3 rounds.
- **E1 and E2 (slow dephasing):** the optimal round is 31–49 ms, shorter than t_nat (63 and 128 ms), because a Fock state with n = 6, or squeezing, gains more by being repeated. Eq. 12 (vacuum) underestimates m by a factor of 1.7–4 here.
- **Squeezing:** only E2 ever picks it (78 of 384 plans, always S(0.25)|0⟩ to S(0.5)|0⟩). Its gain over vacuum at the chosen round lengths is 1–6%.
- **Preparation infidelity:**
  - E1: lowers the best n from 6 to 4 (F = 0.99) and to 3 (F = 0.98); gain at 1 s falls 25.0 → 22.6 → 20.9.
  - E3: keeps |6⟩. Var rises by 13% (F = 0.99) and 27% (F = 0.98) for every m, so the gain is unchanged.
  - E2 and E4: use n = 0, so ε = 0 and nothing changes.
- **Schedule sensitivity at T = 1 s, F = 1, over all 8 schedules:**
  - E1: m 22–25, gain 24–25.
  - E2: m 23–31, gain 43–46.
  - E3: m 146–285, gain 118–191.
  - E4: m 93–139, gain 77–99.

  t_cool matters most, then t_det. t_π matters least (E3: 10 → 50 μs costs 3–6% of the gain).

**Engine checks at finite total signal M = κT (reference schedule, F = 1, per-round b = M·t/T):**
- At the closed-form m*, |engine/closed − 1| ≤ 1.1e-3 for every case with T ≥ 50 ms, except E1 at T = 50 ms (8.6e-3 / 0.13 at M = 0.1 / 0.3) and E1 at T = 200 ms, M = 0.3 (5.5e-3). In those E1 cases each round is long (39–49 ms), so the per-round b is large.
- At T = 10 ms the difference is 0.2–1.4% for E3 and E4, and up to 4% for E1 at M = 0.3.
- The engine's optimal m matches the closed form in 30 of 32 cases:
  - E2 at 1 s: 29 vs 31 (the Var(m) curve is flat; engine/closed − 1 = 2e-7 at m = 31).
  - E3 at 10 ms with M = 0.3: engine m = 1 vs 3. One exposure with a larger per-round signal gains from the finite-b information.
- Caveat on the `gain_engine` column: it compares with m = 1 of the same state, not with the best one-exposure state. For E1 at T ≥ 200 ms it therefore exceeds `gain_closed` (e.g. 74.7 vs 25.0). Compare `m_opt` and the engine/closed ratio, not the two gain columns.
- Rounds with total noise > 50 per round (one exposure of the long budgets) use the closed form in place of the engine.

Placement: Sec. IV, after Eq. 13. A table with one row per experiment, plus the note that preparation cost moves the
best n but not the best round length. Figure `new_schedule_experiments.pdf` and `new_experiment_map.pdf` (b).

## Q3 — when the closed forms hold (`q3_validity.csv`, `q3_validity_curves.csv`)

Natural round of each experiment; signal size M = b at which the engine departs from Eq. 14/14b by 1% and by 10%:

| | n = 0 | n = 1 | n = 3 | n = 5 |
|---|---|---|---|---|
| E1 (1% / 10%) | 0.337 / 1.48 | 0.463 / 0.695 | 0.251 / 0.403 | 0.187 / 0.308 |
| E2 | 0.937 / — | 1.049 / — | 1.245 / — | 1.415 / — |
| E3 | 0.333 / 1.46 | 0.464 / 0.690 | 0.254 / 0.401 | 0.190 / 0.307 |
| E4 | 0.907 / 1.49 | 0.296 / 0.661 | 0.489 / 1.047 | 0.624 / 1.313 |

"—" means the 10% level is not reached for b ≤ 3, because E2's hot bath (γt = 3.5) washes out the signal dependence.
In E1 and E3 (little heating) the 1% threshold falls for n ≥ 1, so higher Fock states leave the weak-force regime first;
in E2 and E4 heating reverses this trend.

**Eq. 15, condition X ≫ 4b²(n+1):** not met at any experiment's natural round. X/(4b²(n+1)) at the 1% threshold is
0.05–5.7, and Eq. 15 is off by 8–90% there. This is expected: the natural round has X ≈ 2.5, while Eq. 15 needs X ≫ 1
(1226: X = 30, 100). Eq. 15 applies only to rounds well beyond t_nat, which none of the optimal plans use.

Placement: Sec. V (validity). One sentence: "for the published traps, the weak-force forms hold to 1% for M ≲ 0.2–0.9,
and Eq. 15 is not needed at the optimal round". Figure `new_validity_experiments.pdf`.

## Q3 — robustness to quasi-static Gaussian dephasing (`q3_gaussian_state_choice.csv`, `q3_gaussian_schedule.csv`)

The noiseless channel is averaged over δν ~ N(0, σ²) with σ = √2/T2, so both models reach 1/e coherence at T2.
- **Formula:** C = Σ_Δ S_Δ e^{−Δ²s²/2}, with Fock penalty f(Γφt) → h₀(σt). The result is exact at b → 0 and was checked against dense Lindblad at 6e-7.
- **Penalty shape (panel a):** the Gaussian penalty is flatter at short rounds and steeper beyond t ≈ 2 T2.

**Where the Markovian conclusion changes:**
- **E1:**
  - The best state differs at 9 of 19 round lengths, all t ≤ 10.5 ms (t/T2 ≤ 0.21). There the Gaussian model prefers squeezed Fock S(r)|3⟩ (r = 0.25–1) over |6⟩, with gains over vacuum of 3.2–17.8 vs 3.1–4.6 (Markov).
  - For t ≥ 14 ms the two models agree: |6⟩ → |1⟩ as t grows.
  - The optimal plans for T ≥ 50 ms keep the same state and m at F = 1, because they use t* ≈ 39–49 ms. At F = 0.99 the Gaussian plan moves from |4⟩, m = 4 to |5⟩, m = 5 at 200 ms, and from m = 22 to m = 23 at 1 s.
  - Gains rise (200 ms: 2.73 → 4.78; 1 s: 25.0 → 45.4), because the Gaussian penalty is smaller at t ≈ 0.8 T2.
- **E2:**
  - The best squeezing differs at 12 of 19 round lengths (2.8–64.5 ms). The Gaussian model always wants more squeezing (r = 0.5–1.0 vs 0.25–0.75).
  - The optimal plans change from S(0.25) m = 31 to S(0.5) m = 33 at 1 s (gain 45.8 → 80.9), and similarly at 200 ms (m = 6 → 7).
- **Unchanged:** n = 0 for E2 and the Fock-vs-squeezed verdict of Q1 at the natural round.

Conclusion: the Markovian state choice holds for rounds of at least 0.3 T2 (E1) or 0.8 T2 (E2). Shorter rounds, and the
amount of squeezing, are model-dependent. Since t* ≈ 0.3–1.0 T2 in the optimal plans, the predicted gain depends on
the noise model by up to ≈ 1.8×, while the plan itself (n, m) hardly moves.

Placement: Sec. V (outlook/robustness). One paragraph plus `new_gaussian_dephasing.pdf`. Present the predicted gain as
a range bounded by the Markovian and quasi-static models.

## Experiment table (`data/1227/experiment_table.csv`)

Reference schedule, F = 0.99, b → 0 optimum; "valid closed form" is the closed form that is exact for that plan;
M_1% is for the plan's n (nearest computed n ∈ {0, 1, 3, 5}).

| | T (ms) | best state | t_sig* (ms) | m_opt | gain | closed form | M_1% |
|---|---|---|---|---|---|---|---|
| E1 | 10 / 50 / 200 / 1000 | \|6⟩ / \|4⟩ / \|4⟩ / \|4⟩ | 9.14 / 49.16 / 49.16 / 44.61 | 1 / 1 / 4 / 22 | 1.00 / 1.00 / 2.52 / 22.6 | Eq. 14b | 0.19–0.25 |
| E2 | 10 / 50 / 200 / 1000 | S(0.5)\|0⟩, then S(0.25)\|0⟩ | 9.20 / 24.20 / 32.53 / 31.46 | 1 / 2 / 6 / 31 | 1.00 / 1.02 / 2.66 / 45.8 | none (engine) | 0.94 |
| E3 | 10 / 50 / 200 / 1000 | \|6⟩ | 2.47 / 2.71 / 2.65 / 2.65 | 3 / 14 / 57 / 285 | 1.92 / 9.55 / 38.2 / 191 | Eq. 14 | 0.19 |
| E4 | 10 / 50 / 200 / 1000 | vacuum | 9.20 / 6.34 / 6.34 / 6.39 | 1 / 7 / 28 / 139 | 1.00 / 4.71 / 19.8 / 98.8 | Eq. 14b | 0.91 |

## Figures (`plots/1227/paper/`)

| file | content |
|---|---|
| `new_experiment_map.pdf` | (a) best state type at N̄ = 2, b → 0, gain over best Fock in each cell, E1–E4 at their natural round; (b) Eq. 12 m_opt map with each experiment's reference-schedule plans (numbers: optimal m) |
| `new_equal_energy.pdf` | (a) Fock \|N̄⟩ vs squeezed vacuum at equal energy with crossovers marked; (b) gain over best Fock vs Γφt (γ = 0 solid, γt = 0.1 engine dashed) |
| `new_schedule_experiments.pdf` | (a) gain over one exposure vs budget, F = 1 and 0.98; (b) optimal round vs budget for the fastest and slowest schedules with t_nat |
| `new_validity_experiments.pdf` | (a) \|engine/Eq. 14 − 1\| vs M for E3; (b) 1% / 10% thresholds per experiment and n with the X = 40b²(n+1) line |
| `new_gaussian_dephasing.pdf` | (a) Markov vs Gaussian penalty vs t/T2; (b) best state and gain over vacuum vs round length, E1 and E2 |

Known cosmetic issue: in `new_gaussian_dephasing.pdf` the "(a)" label touches the y-axis label. Fixing it needs a
figure-only rerun.

## Caveats

- Squeezing is free in the model: its preparation time and infidelity are not in t_d, so squeezed results are best case.
- Squeezed-state tables stop at t = 8/(Γφ + Γc + Γh). The E1/E2 optima lie well inside that limit (31–49 ms vs 198 and 109 ms).
- The squeezing grid is r ∈ {0, 0.25, …, 1}. The E1 Gaussian short-round optimum sits at the top (r = 1), so the true optimum there may lie higher.
- The local search used for N̄ ≥ 5 was validated at N̄ ≤ 2 (286/286).
- One-exposure rounds with total noise > 50 per round use the closed form in place of the engine.
- E2 is off the Q1 map (γt = 3.46 at t_nat); it is shown at the top edge.
- Gaussian model: one quasi-static Gaussian distribution of trap frequency with no fast component. Real traps are in between, so treat the Markov and Gaussian results as two bounds.
