"""Builds 1226_paper_blueprint_verification.ipynb (run from the repo root)."""
import nbformat as nbf

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================================
md(r"""
# 1226 — Paper blueprint: equation-by-equation verification

This notebook follows the reordered flow of `paper-structure-and-reordered-equations.md` (Eqs. 1–15) in the
same order. For each equation it gives the short proof, the code that implements it, and a check against the
simulation. The simulation is the noisy-signal engine, run with our protocol:

**WAIT / SIGNAL** → **SPLIT** → **MEASURE**

1. **WAIT / SIGNAL.** Prepare $\hat S(r)|n\rangle$ and $|\uparrow\rangle$. Drive the force $\kappa$ for
   $t_{sig}$ while cooling, heating and dephasing act. This step is Eq. (10): a Strang split with the exact
   noise channel and the derivative $\partial_b\rho$ carried along.
2. **SPLIT.** Apply the instantaneous SDF $\hat U = |+\rangle\langle+|\hat D(\alpha) + |-\rangle\langle-|\hat D(-\alpha)$.
3. **MEASURE.** Trace out the motion, keep the $2\times2$ spin state, and compute its QFI (Eq. 3) and the
   attainable classical FI.

The language is Python because no Julia toolchain could be installed in this environment. The engine is the
repo's own Python port, `crosscheck_python/engine.py` (the 1113 engine). `crosscheck_python/paper_lib.py`
brings it up to the state of the 1125/1127 Julia notebooks and adds the blueprint's closed forms. §0.2 checks
the port against numbers that the Julia notebooks saved.

Dimensionless units: $t_{sig} = 1$, so `Gp, Gc, Gh` mean $\Gamma_\phi t_{sig}$, $\Gamma_c t_{sig}$ and
$\Gamma_h t_{sig}$, and $b = \kappa t_{sig}$.

**Code map**

| Blueprint eq. | Julia (repo) | Python (`crosscheck_python/`) |
|---|---|---|
| 1, 9 | 1113 cell 3 `NoiseStep` (T^(k) blocks) | `engine.NoiseStep`, `paper_lib.liouvillian` (dense check) |
| 2 | 1113 `qcrb_from_state` (C = Tr[D(2iα)ρ]) | `paper_lib.sdf_spin_state`, `qcrb_curve` |
| 3 | 1113 `qcrb_from_state` (Bloch QFI) | `engine.qfi_from_C`, `paper_lib.qfi_eigen` |
| 4 | 1125 cell 15 `f_drift`, Γ_L | `paper_lib.f` |
| 5–6 | 1113 cell 3 `qcrb_theory` | `engine.qcrb_theory` = `paper_lib.qcrb_th` |
| 7 | 1127 cell 6 (y_opt roots) | `paper_lib.readout_roots`, `min_qcrb_th`, `floor_extreme` |
| 8 | 1113 `crossover_first_order` | `paper_lib.slope0`, `gamma_cross` |
| 10 | 1113 `propagate`, 1127 `q_engine` (adaptive d, 30 steps/Γt) | `paper_lib.propagate`, `engine_min` |
| 11 | 1127 cells 4, 12 `R_leaky`, `m_cross`, `var_budget` | `paper_lib.R_leaky`, `m_cross` |
| 12 | — (new) | `paper_lib.ystar_dead`, `Yx_dead`, `var_floor_dead` |
| 13 | 1127 cell 22 (Tables II, III) | `paper_lib.var_fock_cool`, `m_cross_fock_*` |
| 14 | 1125 cell 17 `qcrb_small`, 1127 cell 10 | `paper_lib.qcrb_weak`, `qcrb_mixed`, `qcrb_weak_series` (new) |
| 15 | 1127 cell 16 `Fmax_strong` | `paper_lib.qfi_strong`, `qfi_strong_AB` |
""")

md(r"""
## Blueprint review: what is right and what needs fixing

I checked every equation by hand and against the engine. The cells below show the numbers.

**Correct as written**
- Eqs. 1, 2, 3, 4, 5, 6, 9, 10, 14, 15.
- Eq. 7, both the readout condition with
  $\gamma_{eff} = 1 + (2\bar n+1)e^{2r}(e^{\Gamma t}-1)$ and the floor $e(2\bar n+1)(\Gamma t)^2/16$.
- Eq. 8, the corrected slope $y_{n,0}e^{2r}(2\bar n+1) - \tfrac12$.
- The dead-time results of Eq. 12, which are new and not in the draft. I derived them independently and they
  match: $y^*(d)$, $\mathrm{Var}_{min}$ and $Y_\times(d)$.
- The checklist items $y_{opt}(2) = 7.056$, $\mathrm{QCRB}_0(1) = 0.3748$ and "unitary" are right. So is the
  attainability angle, with $\theta$ measured from the Bloch-vector direction.

**Needs fixing**
1. **Missing Section III heading.** Eqs. 5–8 have no header. Suggested title: "Section III: Thermal noise — exact closed forms".
2. **One frame for Eq. 10.** $\hat G = \hat a^\dagger - \hat a$ belongs to the engine's real-drive frame. In the
   blueprint frame ($\beta = ib$, readout $\hat D(2a)$) the generator is $\hat G = i(\hat a + \hat a^\dagger)$
   and the squeezer is $\hat S = e^{(r/2)(\hat a^{\dagger2}-\hat a^2)}$. Both frames give identical bounds (§0.3).
3. **The reason given in the Section IV intro is wrong.** "$[\mathcal L_{drive}, \mathcal D[\hat n]] \neq 0$" does
   not explain the missing closed form, because the drive does not commute with cooling either. The real
   reason is that linear jump operators keep the channel displacement-covariant (draft eq. 67), and
   $\hat n$ is quadratic.
4. **Eq. 11 holds only under narrow conditions.** $\mathrm{QFI}_\kappa = T^2f(\Gamma T)^2/\mathrm{QCRB}_0(n,r)$
   holds for (i) the vacuum ($r = 0$, $\bar n = 0$) under any mix of cooling and dephasing and (ii) Fock
   states under weak-force pure dephasing, with $\Gamma \to \Gamma_L$. Fock states under cooling fail too
   (the Laguerre argument shrinks), which is why Eq. 13 exists. For squeezed states, or for $\bar n > 0$, the envelope
   depends on $T$ (§11b shows the failure). Write $\mathrm{QCRB}_0(n,0)$ and state the conditions.
5. **Eq. 12 does not contain the fixed-round results.** It does not reduce to $R_{max}$ or $m_\times$: those
   are fixed-round-length results (draft eqs. 163–169), while Eq. 12 is a fixed-budget result.
   - Keep $R(m) = mf(mx)^2/f(x)^2$, $R_{max}$ and $m_\times$ as their own equation (11b here).
   - State the dead-time model: each round is $t_{sig}$ of signal plus $t_d$ of reset/readout with no signal,
     and $Y_{tot} = \Gamma T_{tot}$ counts the dead time.
   - Keep the integer rule of draft eq. 174.
6. **Symbol collisions.**
   - $y$ is both the readout variable ($4a^2e^{-2r}$, $y_{n,0}$) and the per-round noise
     ($y^* = 2.5129$). Suggest $x^*$ for the second.
   - A/B name both the protocols and the two states in Eq. 8.
   - $X$ is not defined in Eq. 15 ($X \equiv \Gamma_\phi t_{sig}$).
7. **Limits of Eq. 13.**
   - $2\ln2/(y_{n,0}-\tfrac12)$ is valid for $n \ge 1$ only. For $n = 0$ it gives 2.77 against the exact 3.5255.
   - "10–40× earlier" is 9–46× by the exact numbers.
   - At fixed $n$ the windows exist. But if each protocol uses its best $n$, they vanish and the vacuum wins
     wherever division pays (§13c). The paper must say which comparison it makes.
8. **Eq. 14 has two exact extensions** (§14b, §14c, new):
   - mixed noise for Fock states: $f(\Gamma_c - \Gamma_h) \to f(\Gamma_L)$ in Eq. 6;
   - squeezed states under weak-force dephasing: an exact series.

   Table VIII's "everything else" row must shrink accordingly. The cross-reference "extending Eq. (12)"
   should read Eqs. (11)–(12).
9. **The Eq. 7 floor needs $\Gamma > 0$.** For a hot bath ($\Gamma \to 0$, $\Gamma\bar n = \gamma$) there is
   no $\Gamma^2$ floor: the vacuum bound grows linearly, $e(1+2\gamma t)/4$ (§7b).
10. **Minor.**
    - Eq. 3 needs $V \ge 0$: a negative Laguerre value is absorbed as $\pi$ in $\Phi$.
    - Eq. 2 puts $C$ above the diagonal, while draft eq. 150 puts $C^*$ there. Pick one.
    - Draft eq. 140 still lists $K_n = 0.170, 0.090, 0.068, 0.056$. The correct values are
      $\mathrm{QCRB}_0/4 = 0.170, 0.0937, 0.0740, 0.0641$.
""")

# ---------------------------------------------------------------- setup
md("## 0. Setup")
code(r"""
import sys, os, time, subprocess, platform
import numpy as np, scipy, matplotlib
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning); np.seterr(all="ignore")
ROOT = os.path.abspath(".")
sys.path.insert(0, os.path.join(ROOT, "crosscheck_python"))
import engine as eng                      # 1113 port
import paper_lib as P                     # blueprint closed forms + up-to-date engine wrappers
PLOT_DIR = os.path.join(ROOT, "plots", "1226"); os.makedirs(PLOT_DIR, exist_ok=True)
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, matplotlib {matplotlib.__version__}; repo at {commit}")

COLORS = ["#2E5EAA", "#D1495B", "#2A9D8F", "#E9A03B", "#6C4BA6", "#5C5C5C"]   # fixed categorical order
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
PAPER_DIR = os.path.join(PLOT_DIR, "paper_python"); os.makedirs(PAPER_DIR, exist_ok=True)   # plots/1226/paper/ now holds the Julia figures
def save(fig, name):
    fig.savefig(os.path.join(PLOT_DIR, name), dpi=140, bbox_inches="tight")
    # paper copy: vector PDF, notebook titles removed, panel labels (a), (b) added
    axs = fig.get_axes(); titles = [a.get_title() for a in axs]; marks = []
    for k, a in enumerate(axs):
        a.set_title("")
        if len(axs) > 1 and a.get_label() != "<colorbar>":
            marks.append(a.text(-0.12, 1.04, f"({'abcdefgh'[k]})", transform=a.transAxes, fontsize=11, fontweight="bold"))
    fig.savefig(os.path.join(PAPER_DIR, name.replace(".png", ".pdf")), bbox_inches="tight")
    for a, t in zip(axs, titles): a.set_title(t, fontsize=10)
    for m in marks: m.remove()
    plt.show(); plt.close(fig)

CHECKS = []
def check(eq, what, got, ref, tol, rel=True):
    err = abs(got / ref - 1) if rel else abs(got - ref)
    ok = bool(err <= tol); CHECKS.append((eq, what, got, ref, err, tol, ok))
    print(f"  [{'ok' if ok else 'FAIL'}] Eq. {eq}: {what}: {got:.6g} vs {ref:.6g}  ({'rel' if rel else 'abs'} err {err:.1e}, tol {tol:.0e})")
    return ok
""")

md(r"""
### 0.2 Is the code up to date?

`engine.py` was ported from 1113. Since then the Julia notebooks 1125/1127 changed four things, and
`paper_lib` adopts all of them:

1. Exact Laguerre matrix elements for $\hat D(\xi)$ (1127 `displace_exact`). `engine.displace_matrix`
   exponentiates a padded matrix, which truncates for $\alpha \gtrsim 2$.
2. 30 Strang steps per unit $\Gamma t$ (1127). `engine.default_steps` uses 6.
3. An adaptive Fock cutoff: the tail population must be below $10^{-10}$.
4. Squeezed initial states, with the 1113 `squeezed_fock` sign.

The noise step `engine.NoiseStep` and the closed form `engine.qcrb_theory` are unchanged and are reused
directly. This cell checks the port against the saved 1113 outputs and the 1127 tables.
""")
code(r"""
al = np.arange(0.05, 2.6, 0.01)
print("engine.py port vs 1113 saved outputs (b = 2, Fock n):")
for (n, Gp, Gc, Gh, ref) in [(0, 0, 0, 0, 0.67957), (1, 0, 0, 0, 0.374884), (3, 0, 0, 0, 0.256426), (1, 0, 1.0, 0, 1.99675),
                             (1, 0, 0.5, 0.2, 2.39218), (1, 1.0, 0, 0, 1.34845), (1, 3.0, 0, 0, 5.42664), (1, 1.0, 0.3, 0.1, 3.98036)]:
    rho, drho = eng.propagate(eng.fock(n), 2.0, Gp, Gc, Gh)
    check("0.2", f"1113 engine n={n} (Γφ,Γc,Γh)=({Gp},{Gc},{Gh})", eng.qcrb_ideal_curve(rho, drho, al).min(), ref, 2e-5)
# the closed form used everywhere below is the 1113 one, term by term
rng = np.random.default_rng(1)
dmax = max(abs(P.qcrb_th(a, n, r, gc, gh) / eng.qcrb_theory(a, n, r, gc, gh) - 1)
           for a, n, r, gc, gh in zip(rng.uniform(.1, 2, 200), rng.integers(0, 6, 200), rng.uniform(0, .8, 200), rng.uniform(0, 3, 200), rng.uniform(0, 1, 200)))
check("0.2", "paper_lib.qcrb_th == engine.qcrb_theory (200 random points)", dmax, 0.0, 1e-13, rel=False)
# 1127 cell 6 table: y_opt and QCRB_0
for n, y_ref, q_ref in [(0, 1.000, 0.6796), (1, 3.732, 0.3748), (2, 7.056, 0.2960), (3, 10.573, 0.2564), (5, 17.863, 0.2135)]:
    check("0.2", f"1127: y_opt(n={n}) (table rounded to 3 dp)", P.y_opt0(n), y_ref, 5e-4, rel=False)
    check("0.2", f"1127: QCRB_0(n={n}) (table rounded to 4 dp)", P.Q0(n), q_ref, 5e-5, rel=False)
# 1127 cell 10 weak-force table (refined minima, b = 1e-4)
for n, g, ref in [(0, 0.1, 0.71426), (0, 1.0, 1.09737), (1, 1.0, 0.60526), (3, 3.0, 0.95574)]:
    check("0.2", f"1127 weak table, engine n={n} Γφt={g}", P.engine_min(n, 0, 1e-4, g)[0], ref, 3e-5)
""")

md(r"""
### 0.3 One protocol, two frames

The blueprint writes $\beta = ib$ with readout $\hat D(2a)$. The engine uses a real drive with readout
$\hat D(2i\alpha)$. The two frames differ by the rotation $e^{-i\pi\hat n/2}$, and every noise channel here is
invariant under it, so the bounds must agree. We run both frames literally and compare them to a
brute-force Lindblad solution: the dense Liouvillian of Eq. 1, with $\partial_b$ taken by central differences.
""")
code(r"""
d = 18
for (n, r, b, gp, gc, gh) in [(1, 0.3, 0.4, 0.5, 0.3, 0.1), (2, 0.0, 0.8, 1.0, 0.0, 0.0), (0, 0.5, 0.6, 0.2, 0.4, 0.4)]:
    out = {}
    for fr in ("engine", "blueprint"):
        rho0 = np.outer(*(2 * [P.squeezed_fock(n, r, d, fr)]))
        r1, d1 = P.propagate(rho0, b, gp, gc, gh, steps=800, frame=fr)
        r2, d2 = P.brute_propagate(rho0, b, gp, gc, gh, fr)
        out[fr] = (P.qcrb_at(r1, d1, 0.8, fr), P.qcrb_at(r2, d2, 0.8, fr))
    print(f"n={n} r={r} b={b} (Γφ,Γc,Γh)=({gp},{gc},{gh}), a = 0.8:  engine frame {out['engine'][0]:.8f} | blueprint frame {out['blueprint'][0]:.8f} | brute Lindblad {out['blueprint'][1]:.8f}")
    check("0.3", "blueprint frame = engine frame", out["blueprint"][0], out["engine"][0], 1e-10)
    check("0.3", "Strang engine = brute Lindblad", out["blueprint"][0], out["blueprint"][1], 1e-6)
""")

# ---------------------------------------------------------------- Section II
md(r"""
## Section II — Physical model, readout and unified QFI

### Eq. (1): the full master equation
$$\dot\rho = -i[\hat H_{drive},\rho] + \Gamma_c\mathcal D[\hat a]\rho + \Gamma_h\mathcal D[\hat a^\dagger]\rho + \Gamma_\phi\mathcal D[\hat n]\rho$$

Here $\mathcal D[\hat L]\rho = \hat L\rho\hat L^\dagger - \tfrac12\{\hat L^\dagger\hat L,\rho\}$, and the drive
$\hat H_{drive}$ displaces at the rate $\kappa$.

**Check.** The engine (Eqs. 9–10) must solve this equation. We compare it with the exact matrix
exponential of the dense generator, for squeezed and Fock states and every noise mix, including net heating.
""")
code(r"""
d = 16
rows = []
for (n, r, b, gp, gc, gh) in [(0, 0.0, 0.5, 0.3, 0.0, 0.0), (1, 0.4, 0.5, 0.0, 0.5, 0.1), (2, 0.2, 0.3, 0.6, 0.2, 0.2), (1, 0.0, 0.4, 0.1, 0.0, 0.3)]:
    rho0 = np.outer(*(2 * [P.squeezed_fock(n, r, d, "blueprint")]))
    r1, d1 = P.propagate(rho0, b, gp, gc, gh, steps=1000, frame="blueprint")
    r2, d2 = P.brute_propagate(rho0, b, gp, gc, gh, "blueprint")
    e_r, e_d = np.abs(r1 - r2).max(), np.abs(d1 - d2).max()
    print(f"  n={n} r={r} b={b} (Γφ,Γc,Γh)=({gp},{gc},{gh}): max|Δρ| = {e_r:.1e}, max|Δ∂ρ| = {e_d:.1e}")
    check(1, f"engine solves Eq. 1, case {(n, r, gp, gc, gh)}", e_r, 0.0, 1e-6, rel=False)
""")

md(r"""
### Eq. (2): SPLIT — the coherence is a characteristic function
$$\rho_{spin} = \tfrac12\begin{pmatrix}1 & C\\ C^* & 1\end{pmatrix},\qquad C(a,b) = \mathrm{Tr}[\hat D(2a)\rho(t_{sig})]$$

**Proof.** With $|\uparrow\rangle = (|+\rangle+|-\rangle)/\sqrt2$ and
$\hat U = |+\rangle\langle+|\hat D(a) + |-\rangle\langle-|\hat D(-a)$, the matrix element is
$\langle+|\mathrm{Tr}_{HO}[\hat U(|\uparrow\rangle\langle\uparrow|\otimes\rho)\hat U^\dagger]|-\rangle = \tfrac12\mathrm{Tr}[\hat D(a)\rho\hat D(-a)^\dagger] = \tfrac12\mathrm{Tr}[\hat D(2a)\rho]$,
using $\hat D(a)^2 = \hat D(2a)$. The diagonal elements equal $\tfrac12$ because $\hat U$ is unitary
(draft eqs. 50–55).

**Check.** Build the full spin ⊗ motion state after WAIT/SIGNAL, apply the SDF, take the partial trace, and
compare with the shortcut.
""")
code(r"""
n, r, b, gp, gc, gh, a = 2, 0.3, 0.7, 0.8, 0.3, 0.1, 0.9
rho, drho = P.engine_state(n, r, b, gp, gc, gh, frame="blueprint")
S = P.sdf_spin_state(rho, a, "blueprint")
C = np.trace(P.displace_exact(2 * a, rho.shape[0]) @ rho)
print("spin state after the split (|+>,|-> basis):\n", np.round(S, 6))
check(2, "rho_spin[+,-] = C/2", abs(S[0, 1] - C / 2), 0.0, 1e-9, rel=False)
check(2, "rho_spin[+,+] = 1/2", abs(S[0, 0] - 0.5), 0.0, 1e-9, rel=False)
""")

md(r"""
### Eq. (3): MEASURE — unified QFI, phase term plus contrast term
$$\mathrm{QFI}_b = |\partial_bC|^2 + \frac{(\mathrm{Re}[C^*\partial_bC])^2}{1-|C|^2} = V^2(\partial_b\Phi)^2 + \frac{(\partial_bV)^2}{1-V^2}$$

**Proof.** For a qubit with Bloch vector $\vec r = (\mathrm{Re}\,C, \mathrm{Im}\,C, 0)$, the Bures/SLD QFI is
$|\partial\vec r|^2 + (\vec r\cdot\partial\vec r)^2/(1-|\vec r|^2)$. Writing $C = Ve^{-i\Phi}$ with $V \ge 0$
gives $|\partial C|^2 = (\partial V)^2 + V^2(\partial\Phi)^2$ and $\mathrm{Re}[C^*\partial C] = V\partial V$.
Combining the two terms in $\partial V$ gives the right-hand side.

**Attainability** (checklist item). Measure $\hat\sigma_\theta$ in the equatorial plane, with $\theta$ the
angle from the Bloch vector. The classical FI is
$(\hat n_\theta\cdot\partial\vec r)^2/(1-(\hat n_\theta\cdot\vec r)^2)$. It is largest along the SLD direction,
$\tan\theta_{opt} = (1-V^2)V\partial\Phi/\partial V$, and there it equals the QFI.

**Check.** Compute the QFI three ways from the simulated spin state: the eigen-decomposition definition
(draft eq. 9), the Bloch formula, and the phase + contrast split. Then scan $\theta$. A finite signal under
dephasing has a nonzero contrast term, while cooling alone has none.
""")
code(r"""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for idx, (lab, n, r, b, gp, gc, gh, a) in enumerate([("dephasing, b = 0.8 (contrast ≠ 0)", 1, 0.0, 0.8, 2.0, 0, 0, 0.9),
                                                    ("cooling only, b = 0.8 (contrast = 0)", 1, 0.3, 0.8, 0, 0.5, 0.1, 0.9)]):
    rho, drho = P.engine_state(n, r, b, gp, gc, gh, frame="blueprint")
    S = P.sdf_spin_state(rho, a, "blueprint"); dS = P.sdf_spin_state(drho, a, "blueprint")
    q_eig = P.qfi_eigen(S, dS)
    D = P.displace_exact(2 * a, rho.shape[0]); C = np.trace(D @ rho); dC = np.trace(D @ drho)
    q_bloch = eng.qfi_from_C(C, dC)
    V, Phi = abs(C), -np.angle(C); dV = np.real(np.conj(C) * dC) / V; dPhi = -np.imag(np.conj(C) * dC) / V ** 2
    phase, contrast = V ** 2 * dPhi ** 2, dV ** 2 / (1 - V ** 2)
    print(f"{lab}: QFI eigen {q_eig:.8f} | Bloch {q_bloch:.8f} | phase {phase:.6f} + contrast {contrast:.2e} = {phase + contrast:.8f}")
    check(3, f"eigen = Bloch, {lab}", q_eig, q_bloch, 1e-8)
    check(3, f"Bloch = phase + contrast, {lab}", phase + contrast, q_bloch, 1e-10)
    # attainability: FI(theta) for a projective equatorial measurement, theta from the Bloch vector
    rv = np.array([V, 0.0]); dr = np.array([dV, V * dPhi])
    th = np.linspace(-np.pi / 2, np.pi / 2, 4001)
    FI = (np.cos(th) * dr[0] + np.sin(th) * dr[1]) ** 2 / (1 - (V * np.cos(th)) ** 2)
    t_opt = np.arctan((1 - V ** 2) * V * dPhi / dV) if abs(dV) > 1e-14 else np.pi / 2
    FIopt = (np.cos(t_opt) * dr[0] + np.sin(t_opt) * dr[1]) ** 2 / (1 - (V * np.cos(t_opt)) ** 2)
    check(3, f"FI at θ_opt = QFI (attainable), {lab}", FIopt, q_bloch, 1e-10)
    ax[idx].plot(np.degrees(th), FI, color=COLORS[0], label="classical FI of σ_θ")
    ax[idx].axhline(q_bloch, color=COLORS[1], ls="--", lw=1.2, label="QFI, Eq. 3")
    ax[idx].axvline(np.degrees(t_opt), color=COLORS[5], ls=":", lw=1.2, label="θ_opt formula")
    ax[idx].set_xlabel("θ from the Bloch vector (deg)"); ax[idx].set_title(lab, fontsize=10)
ax[0].set_ylabel("Fisher information"); ax[0].legend(fontsize=8)
save(fig, "eq03_attainability.png")
""")

md(r"""
### Eq. (4): the exact drift law for the mean amplitude
$$\langle\hat a\rangle(T) = i\kappa T f(\Gamma_LT),\quad f(y) = \frac2y(1-e^{-y/2}),\quad \Gamma_L = \Gamma_\phi+\Gamma_c-\Gamma_h$$

**Proof.** In the Heisenberg picture, $\tfrac{d}{dt}\langle\hat a\rangle = \langle\mathcal L^\dagger[\hat a]\rangle$ with
$\mathcal D^\dagger[\hat L](\hat a) = \hat L^\dagger\hat a\hat L - \tfrac12\{\hat L^\dagger\hat L,\hat a\}$. This
gives $-\tfrac{\Gamma_c}{2}\hat a$ for $\hat L = \hat a$, $+\tfrac{\Gamma_h}{2}\hat a$ for $\hat L = \hat a^\dagger$,
and $-\tfrac{\Gamma_\phi}{2}\hat a$ for $\hat L = \hat n$ (using $\hat n\hat a = \hat a(\hat n - 1)$). The equation
closes on $\langle\hat a\rangle$ alone, so $\tfrac{d}{dt}\langle\hat a\rangle = i\kappa - \tfrac{\Gamma_L}{2}\langle\hat a\rangle$
for **any** initial state with $\langle\hat a\rangle_0 = 0$. Integrating gives the formula.

**Check.** Compute $\mathrm{Tr}[\hat a\rho(T)]$ from the engine for a squeezed Fock state as the dephasing
grows, plus one net-heating case ($\Gamma_L < 0$, where $f > 1$).
""")
code(r"""
fig, ax = plt.subplots(figsize=(6.4, 3.8))
gps = np.array([0.0, 0.3, 1.0, 2.0, 4.0, 8.0])
for k, (n, r, b, gc, gh) in enumerate([(2, 0.4, 0.8, 0.3, 0.1), (0, 0.0, 0.5, 0.0, 0.0), (1, 0.2, 0.6, 1.0, 0.2)]):
    vals = []
    for gp in gps:
        rho, _ = P.engine_state(n, r, b, gp, gc, gh, frame="blueprint")
        am = np.trace(P.ladder(rho.shape[0]) @ rho)
        vals.append(am.imag); check(4, f"<a> n={n} r={r} Γ_L t={gp + gc - gh:.2f}", am.imag, b * P.f(gp + gc - gh), 3e-5)
    yy = np.linspace(0, 9, 200)
    ax.plot(yy + gc - gh, b * P.f(yy + gc - gh), color=COLORS[k], lw=1.4)
    ax.plot(gps + gc - gh, vals, "o", ms=7, mfc="white", mec=COLORS[k], label=f"engine, n={n}, r={r}, b={b}")
rho, _ = P.engine_state(1, 0.0, 0.5, 0.05, 0.0, 0.4, frame="blueprint")
am = np.trace(P.ladder(rho.shape[0]) @ rho).imag
check(4, "<a> net heating, Γ_L t = −0.35 (f > 1)", am, 0.5 * P.f(-0.35), 3e-5)
ax.set_xlabel(r"$\Gamma_L t_{sig}$"); ax.set_ylabel(r"Im$\langle a\rangle$ = $b\,f(\Gamma_L t)$")
ax.set_title("Eq. 4: lines = κT f(Γ_L T), markers = engine", fontsize=10); ax.legend(fontsize=8)
save(fig, "eq04_drift_law.png")
""")

# ---------------------------------------------------------------- Section III
md(r"""
## Section III — Thermal noise: exact closed forms *(this heading is missing in the blueprint)*

### Eq. (5): the rate dictionary and the thermal characteristic function
$$\Gamma = \Gamma_c-\Gamma_h,\quad 2\bar n+1 = \frac{\Gamma_c+\Gamma_h}{\Gamma_c-\Gamma_h},\qquad \chi_{th}(\eta,t) = \chi_0(\eta e^{-\Gamma t/2})\exp\!\left[-\tfrac{2\bar n+1}{2}|\eta|^2(1-e^{-\Gamma t})\right]$$

**Proof.** The standard thermal bath has $\Gamma_c = \Gamma(\bar n+1)$ and $\Gamma_h = \Gamma\bar n$; invert these.
The diffusion coefficient $(2\bar n+1)(1-e^{-\Gamma t}) = (\Gamma_c+\Gamma_h)t\,(1-e^{-Kt})/(Kt)$ is analytic
in $K = \Gamma_c-\Gamma_h$. So the formula continues to pure heating ($K < 0$) and to the hot bath
($K \to 0$: $2\gamma t$).

**Check.** Take the undriven engine state ($b = 0$) under cooling, heating only, and a hot bath, and compare
$\mathrm{Tr}[\rho\hat D(\eta)]$ with the formula.
""")
code(r"""
fig, ax = plt.subplots(figsize=(6.4, 3.8))
n, r = 1, 0.3
etas = np.linspace(0, 2.4, 25)
for k, (lab, gc, gh) in enumerate([("cooling", 0.6, 0.0), ("cooling + heating", 0.6, 0.2), ("heating only (Γ<0)", 0.0, 0.3), ("hot bath Γc = Γh", 0.3, 0.3)]):
    rho, _ = P.engine_state(n, r, 0.0, 0.0, gc, gh, frame="blueprint", d=60)
    chi0 = lambda e: np.exp(-abs(e * np.exp(-r)) ** 2 / 2) * P.lag(n, abs(e * np.exp(-r)) ** 2)   # <n|D(eta e^{-r})|n>, real eta
    eng_chi = np.array([np.trace(rho @ P.displace_exact(e, rho.shape[0])).real for e in etas])
    th = np.array([P.chi_thermal(e, chi0, gc, gh) for e in etas])
    check(5, f"χ_th, {lab}", np.abs(eng_chi - th).max(), 0.0, 1e-9, rel=False)
    ee = np.linspace(0, 2.4, 300)
    ax.plot(ee, [P.chi_thermal(e, chi0, gc, gh) for e in ee], color=COLORS[k], lw=1.4)
    ax.plot(etas, eng_chi, "o", ms=6, mfc="white", mec=COLORS[k], label=lab)
ax.set_xlabel("η (real)"); ax.set_ylabel(r"$\chi(\eta)$"); ax.legend(fontsize=8)
ax.set_title("Eq. 5: n = 1, r = 0.3 — lines formula, markers engine", fontsize=10)
save(fig, "eq05_characteristic.png")
""")

md(r"""
### Eq. (6): the exact drift-corrected thermal QCRB
$$\mathrm{QCRB}_{th}(a) = \frac{e^{4a^2B_{var}}}{16a^2f(\Gamma t)^2[L_n(4a^2e^{-\Gamma t-2r})]^2},\qquad B_{var} = (2\bar n+1)(1-e^{-\Gamma t})+e^{-\Gamma t-2r}$$

**Proof.** Linear jump operators make the channel displacement-covariant (draft eq. 67). So the driven state
is $\hat D(\tilde\beta)\rho_{undriven}\hat D^\dagger(\tilde\beta)$ with $\tilde\beta = ib f(\Gamma t)$, and the
coherence becomes $C = e^{-i\,4abf}\chi_{th}(2a)$. By Eq. 5,
$\chi_{th}(2a) = e^{-2a^2B_{var}}L_n(4a^2e^{-\Gamma t-2r})$. The envelope does not depend on $b$, so only the
phase term of Eq. 3 survives: $\mathrm{QFI} = 16a^2f^2V^2$. This is exact at **any** signal size.

**Check.** Engine QCRB(a) against Eq. 6 at finite $b$ up to 1, with squeezing, heating and a hot bath.
""")
code(r"""
fig, ax = plt.subplots(figsize=(7, 4))
aa = np.arange(0.15, 2.6, 0.01)
for k, (n, r, b, gc, gh) in enumerate([(0, 0.0, 1.0, 0.0, 0.0), (1, 0.3, 0.5, 0.4, 0.1), (2, 0.0, 1.0, 0.0, 0.3), (3, 0.5, 0.7, 0.2, 0.2)]):
    rho, drho = P.engine_state(n, r, b, 0.0, gc, gh)
    qe = P.qcrb_curve(rho, drho, aa)
    th = np.array([P.qcrb_th(a, n, r, gc, gh) for a in aa])
    good = th < 50
    check(6, f"engine/Eq.6 over the a curve, n={n} r={r} b={b} Γc={gc} Γh={gh}", np.max(np.abs(qe[good] / th[good] - 1)), 0.0, 1e-4, rel=False)
    check(6, f"engine min = Eq.6 min, n={n} r={r} b={b} Γc={gc} Γh={gh}", P.engine_min(n, r, b, 0, gc, gh)[0], P.min_qcrb_th(n, r, gc, gh)[0], 5e-6)
    ax.semilogy(aa, th, color=COLORS[k], lw=1.4, label=f"n={n}, r={r}, b={b}, (Γc,Γh)t=({gc},{gh})")
    ax.semilogy(aa[::12], qe[::12], "o", ms=5, mfc="white", mec=COLORS[k])
ax.set_ylim(0.4, 50); ax.set_xlabel("readout a"); ax.set_ylabel("QCRB")
ax.set_title("Eq. 6: lines closed form, markers engine (WAIT/SIGNAL → SPLIT → MEASURE)", fontsize=10); ax.legend(fontsize=8)
save(fig, "eq06_thermal_qcrb.png")
""")

md(r"""
### Eq. (7): the optimal readout, node hopping, and the extreme-noise floor
$$L_n(y)-\gamma_{eff}yL_n(y)+2yL_n'(y) = 0,\quad \gamma_{eff} = 1+(2\bar n+1)e^{2r}(e^{\Gamma t}-1),\qquad \min_a\mathrm{QCRB}_{th}\xrightarrow{\Gamma t\to\infty}\tfrac{e(2\bar n+1)}{16}(\Gamma t)^2$$

**Proof.**
- **Readout condition.** With $y = 4a^2e^{-\Gamma t-2r}$, $\mathrm{QFI}\propto y\,e^{-\gamma_{eff}y}L_n(y)^2$, where
  $\gamma_{eff} = e^{\Gamma t+2r}B_{var}$. Setting the derivative to zero gives the condition. It has one root
  per Laguerre lobe, and the global minimum can jump between lobes ("node hopping").
- **Floor.** As $\Gamma t\to\infty$: $B_{var}\to 2\bar n+1$, $f\to 2/\Gamma t$ and $L_n\to 1$, so
  $\mathrm{QCRB}\to e^u(2\bar n+1)(\Gamma t)^2/(16u)$ with $u = 4a^2(2\bar n+1)$. This is smallest at $u = 1$.
  It needs $\Gamma > 0$.

**Check (a).** Lobe roots of the condition against the numerical argmin of the engine, along $\Gamma_ct$, for $n = 3$.
""")
code(r"""
n, r = 3, 0.0
gts = np.linspace(0.0, 0.5, 26)
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
roots_a = [[P.a_from_y(y, r, g, 0) for y in P.readout_roots(n, P.gamma_eff(r, g, 0))] for g in gts]
for lobe in range(n + 1):
    ax[0].plot(gts, [ra[lobe] if len(ra) > lobe else np.nan for ra in roots_a], color=COLORS[5], lw=1, alpha=0.6)
a_cf = [P.min_qcrb_th(n, r, g, 0)[1] for g in gts]
ax[0].plot(gts, a_cf, color=COLORS[0], lw=2.2, label="global optimum, Eq. 7")
a_eng = []
for g in gts[::3]:
    q, a = P.engine_min(n, r, 0.5, 0.0, g, 0.0); a_eng.append(a)
    q_cf, a_c, _ = P.min_qcrb_th(n, r, g, 0)
    check(7, f"engine min QCRB = Eq.7 root value, n=3, Γct={g:.2f}", q, q_cf, 1e-5)
ax[0].plot(gts[::3], a_eng, "o", ms=7, mfc="white", mec=COLORS[1], label="engine argmin, b = 0.5")
ax[0].set_xlabel(r"$\Gamma_c t_{sig}$"); ax[0].set_ylabel(r"$a_{opt}$"); ax[0].legend(fontsize=8)
ax[0].set_title("Eq. 7a: grey = one root per Laguerre lobe; jumps = node hopping", fontsize=10)

gts2 = np.logspace(-1, 1.7, 40)
for k, (n, nbar) in enumerate([(0, 0.0), (3, 0.0), (0, 0.5), (3, 0.5)]):
    gh_of = lambda G: G * nbar; gc_of = lambda G: G * (nbar + 1)
    ratio = [P.min_qcrb_th(n, 0, gc_of(G), gh_of(G))[0] / G ** 2 for G in gts2]
    ax[1].loglog(gts2, ratio, color=COLORS[k], label=f"n={n}, n̄={nbar}")
    ax[1].axhline(np.e * (2 * nbar + 1) / 16, color=COLORS[k], ls=":", lw=1)
    check(7, f"floor at Γt=50, n={n}, n̄={nbar}", ratio[-1], np.e * (2 * nbar + 1) / 16, 2e-3)
G = 10.0; q, _ = P.engine_min(2, 0.0, 0.5, 0.0, G * 1.5, G * 0.5)
check(7, "engine at Γt = 10, n = 2, n̄ = 0.5 vs Eq. 6 optimum (Strang residual 2.3e-5)", q, P.min_qcrb_th(2, 0, G * 1.5, G * 0.5)[0], 5e-5)
ax[1].set_xlabel(r"$\Gamma t_{sig}$ ($\Gamma = \Gamma_c-\Gamma_h$)"); ax[1].set_ylabel(r"min QCRB / $(\Gamma t)^2$")
ax[1].set_title("Eq. 7b: dotted = e(2n̄+1)/16", fontsize=10); ax[1].legend(fontsize=8)
save(fig, "eq07_readout_and_floor.png")
# hot bath: no Gamma^2 floor, the vacuum bound grows linearly e(1+2γt)/4
for gt in (1.0, 5.0, 20.0):
    check(7, f"hot bath (Γ→0), vacuum: min QCRB = e(1+2γt)/4 at γt={gt}", P.min_qcrb_th(0, 0, gt, gt)[0], np.e * (1 + 2 * gt) / 4, 1e-6)
""")

md(r"""
### Eq. (8): the corrected initial slope and the first-order crossover
$$\left.\frac{\partial\ln\mathrm{QCRB}_{th}}{\partial(\Gamma t)}\right|_0 = y_{n,0}e^{2r}(2\bar n+1)-\tfrac12,\qquad \Gamma^{(th)}_{cross}t = \frac{\ln\mathrm{QCRB}_B(0)-\ln\mathrm{QCRB}_A(0)}{e^{2r}(2\bar n+1)(y_{A,0}-y_{B,0})}$$

**Proof** (envelope theorem: the optimum does not move to first order).
- At fixed $a$:
  $\partial_\epsilon\ln\mathrm{QCRB} = 4a^2\partial_\epsilon B_{var} - 2f'/f - 2\partial_\epsilon\ln L_n$.
- At $\epsilon = 0$: $\partial_\epsilon B_{var} = 2\bar n+1-e^{-2r}$ and $f'/f = -\tfrac14$. With the noiseless root
  condition, $-2\partial_\epsilon\ln L_n = 2yL_n'/L_n = y-1$.
- With $4a^2 = ye^{2r}$ the sum is $ye^{2r}(2\bar n+1) - y + \tfrac12 + y - 1$, which gives the formula.
- The draft's eq. 115, $e^{2r}(2\bar n+1)(y-1)+\tfrac12$, comes from the extra $B_{var}$ in the denominator of its eq. 109.

**Check.** A finite-difference slope of the exact minimum against the formula and against draft eq. 115. Then
the first-order crossover against the exact intersection.
""")
code(r"""
print(" n    r   n̄  | numerical  Eq.8     draft eq.115")
for n, r, nbar in [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (1, 0.2, 0), (1, 0, 0.5), (2, 0.1, 1.0)]:
    h = 1e-5
    q = lambda e: P.min_qcrb_th(n, r, e * (nbar + 1), e * nbar)[0]
    num = (np.log(q(h)) - np.log(q(0.0))) / h
    print(f" {n}  {r:4.1f} {nbar:4.1f} | {num:8.4f}  {P.slope0(n, r, nbar):8.4f}  {P.slope_draft_eq115(n, r, nbar):8.4f}")
    check(8, f"slope n={n} r={r} n̄={nbar}", num, P.slope0(n, r, nbar), 2e-3)

fig, ax = plt.subplots(figsize=(6.6, 4))
gts = np.linspace(0, 0.35, 300)
for n in range(4):
    ax.semilogy(gts, [P.min_qcrb_th(n, 0, g, 0)[0] for g in gts], color=COLORS[n], label=f"n = {n}, Eq. 6/7")
from scipy.optimize import brentq
def first_cross(nA, nB, gmax=0.6):
    dq = lambda g: P.min_qcrb_th(nA, 0, g, 0)[0] - P.min_qcrb_th(nB, 0, g, 0)[0]
    gg = np.linspace(1e-4, gmax, 1200); v = np.array([dq(g) for g in gg]); i = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0][0]
    return brentq(dq, gg[i], gg[i + 1])
for (nA, nB) in [(1, 0), (2, 1), (3, 2)]:
    g1 = P.gamma_cross(nA, nB); gx = first_cross(nA, nB)
    print(f"  n={nA} vs n={nB}: first-order Γt = {g1:.4f}, exact first intersection {gx:.4f} (ratio {g1 / gx:.2f})")
    ax.axvline(g1, color=COLORS[nA], ls=":", lw=1); ax.axvline(gx, color=COLORS[nA], ls="-", lw=0.6, alpha=0.5)
    check(8, f"first-order crossover n={nA}/{nB} vs exact first intersection (estimate, 5% tol)", g1, gx, 0.05)
ax.set_xlabel(r"$\Gamma_c t_{sig}$"); ax.set_ylabel("min QCRB"); ax.legend(fontsize=8)
ax.set_title("Eq. 8: dotted = first-order crossovers", fontsize=10)
save(fig, "eq08_slope_crossover.png")
""")

# ---------------------------------------------------------------- Section IV
md(r"""
## Section IV — The operator-splitting engine

### Eq. (9): the block-diagonal exact noise propagator
$$\dot\rho^{(k)}_m = \Gamma_c\sqrt{(m+1)(m+k+1)}\rho^{(k)}_{m+1}+\Gamma_h\sqrt{m(m+k)}\rho^{(k)}_{m-1}-\Big[\tfrac{\Gamma_c}{2}(2m+k)+\tfrac{\Gamma_h}{2}(2m+k+2)+\tfrac{\Gamma_\phi}{2}k^2\Big]\rho^{(k)}_m,\qquad \mathcal E_{noise}(\tau) = \bigoplus_k e^{T^{(k)}\tau}$$

**Proof.** Take matrix elements $\langle m|\cdot|m+k\rangle$ of the three dissipators. Every term keeps $k$ fixed,
so the generator is block-diagonal.

**Check.** The block exponentials against the dense Liouvillian exponential at $b = 0$. Also check that the
trace is conserved with the cutoff clamp of Appendix B and that the map stays positive.
""")
code(r"""
d = 20
rng = np.random.default_rng(7)
X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); rho0 = X @ X.conj().T; rho0 /= np.trace(rho0)
for (gp, gc, gh) in [(0.7, 0, 0), (0, 0.9, 0.3), (0.4, 0.5, 0.5), (1.2, 0.1, 0.6)]:
    blk = eng.NoiseStep(gp, gc, gh, 1.0, d).apply(rho0)
    dense = (P.expm(P.liouvillian(d, 0.0, gp, gc, gh)) @ rho0.reshape(-1)).reshape(d, d)
    check(9, f"blocks = dense exp, (Γφ,Γc,Γh)=({gp},{gc},{gh})", np.abs(blk - dense).max(), 0.0, 1e-12, rel=False)
    check(9, f"trace conserved with cutoff clamp, ({gp},{gc},{gh})", abs(np.trace(blk) - 1), 0.0, 1e-12, rel=False)
    check(9, f"positivity, min eigenvalue ({gp},{gc},{gh})", min(0, np.linalg.eigvalsh((blk + blk.conj().T) / 2).min()), 0.0, 1e-13, rel=False)
""")

md(r"""
### Eq. (10): the palindromic Strang pipeline and the exact derivative
$$\rho_N = \mathcal E(\tfrac{\Delta t}{2})\,\mathcal U_{\Delta\beta}\big[\mathcal E(\Delta t)\,\mathcal U_{\Delta\beta}\big]^{N-1}\mathcal E(\tfrac{\Delta t}{2})\rho_0,\qquad \partial_b(\mathcal U_{\Delta\beta}\rho) = \mathcal U_{\Delta\beta}(\partial_b\rho)+\tfrac1N[\hat G,\mathcal U_{\Delta\beta}\rho]$$

**Proof.**
- **Order.** The sequence is palindromic, so its error expansion contains only odd powers of $\Delta t$. The
  local error is $O(\Delta t^3)$, the global error $O(N^{-2})$. Lie ordering $\mathcal E\,\mathcal U$ leaves an
  error of $O(N^{-1})$.
- **Derivative.** $\partial_b\hat D(\Delta\beta) = N^{-1}\hat G\hat D$ and $\hat G^\dagger = -\hat G$ give the product rule.
- **Frame.** $\hat G = \hat a^\dagger - \hat a$ in the engine frame and $\hat G = i(\hat a+\hat a^\dagger)$ for $\beta = ib$.

The production setting, 30 steps per unit $\Gamma t$ (1127), leaves a relative QCRB residual of about
$(\Gamma\Delta t)^2/48 = 2.3\times10^{-5}$. Engine checks that run there use a tolerance of $5\times10^{-5}$.

**Check.** Error against brute force as a function of $N$ for both orderings (Appendix B). Also the propagated
$\partial_b\rho$ against a central finite difference of the engine.
""")
code(r"""
d = 16; n, r, b, gp, gc, gh = 1, 0.3, 0.6, 0.8, 0.4, 0.1
rho0 = np.outer(*(2 * [P.squeezed_fock(n, r, d, "blueprint")]))
rb, db = P.brute_propagate(rho0, b, gp, gc, gh, "blueprint")
Ns = np.array([8, 16, 32, 64, 128, 256, 512])
err = {s: [] for s in ("strang", "lie")}; derr = []
for N in Ns:
    for s in err:
        rN, dN = P.propagate(rho0, b, gp, gc, gh, steps=int(N), frame="blueprint", scheme=s)
        err[s].append(np.abs(rN - rb).max())
        if s == "strang": derr.append(np.abs(dN - db).max())
p_strang = np.polyfit(np.log(Ns[2:]), np.log(err["strang"][2:]), 1)[0]
p_lie = np.polyfit(np.log(Ns[2:]), np.log(err["lie"][2:]), 1)[0]
check(10, "Strang global order (slope of log err vs log N)", p_strang, -2.0, 0.05, rel=False)
check(10, "Lie global order", p_lie, -1.0, 0.05, rel=False)
h = 1e-5
rp, _ = P.propagate(rho0, b + h, gp, gc, gh, steps=256, frame="blueprint"); rm, _ = P.propagate(rho0, b - h, gp, gc, gh, steps=256, frame="blueprint")
_, d256 = P.propagate(rho0, b, gp, gc, gh, steps=256, frame="blueprint")
check(10, "propagated ∂ρ = finite difference of the same pipeline", np.abs(d256 - (rp - rm) / (2 * h)).max(), 0.0, 1e-8, rel=False)
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.loglog(Ns, err["strang"], "o-", color=COLORS[0], label=f"Strang ρ (slope {p_strang:.2f})")
ax.loglog(Ns, derr, "s--", color=COLORS[2], label="Strang ∂ρ")
ax.loglog(Ns, err["lie"], "o-", color=COLORS[1], label=f"Lie ρ (slope {p_lie:.2f})")
ax.set_xlabel("steps N"); ax.set_ylabel("max |error| vs exact Lindblad"); ax.legend(fontsize=8)
ax.set_title("Eq. 10 / App. B: n=1, r=0.3, b=0.6, (Γφ,Γc,Γh)t=(0.8,0.4,0.1)", fontsize=10)
save(fig, "eq10_strang_convergence.png")
""")

# ---------------------------------------------------------------- Section V
md(r"""
## Section V — Repeated vs accumulated

### Eq. (11): bookkeeping for several shots and the leaky-integrator law
$$R(m) = \frac{\mathrm{QCRB}_A(\kappa)}{\mathrm{QCRB}_B(\kappa)},\qquad \mathrm{Var}(M)\ge m\,\mathrm{QCRB}_{round}\!\left(\tfrac{\Gamma T}{m},\tfrac{M}{m}\right),\qquad \mathrm{QFI}_\kappa(T) = \frac{T^2f(\Gamma T)^2}{\mathrm{QCRB}_0}$$

**Proofs.**
- **Additivity.** The QFI is additive over the $m$ independent rounds of protocol A (draft eq. 157): the SLD
  of $\rho^{\otimes m}$ is $\sum_i\hat L_i$, and every cross term vanishes because $\mathrm{Tr}[\rho\hat L] = 0$.
- **Chain rule.** $b = \kappa T$ gives $\mathrm{QFI}_\kappa = T^2\,\mathrm{QFI}_b$.
- **Third formula.** It needs a $T$-independent envelope. **Condition (blueprint fix 4):** this holds only for
  the vacuum under pure cooling, and for Fock states under weak-force dephasing with $\Gamma = \Gamma_L$.

**Check (a).** The QFI of the full $2^m$-dimensional spin product state is $m$ times the single-round value.
This is the draft's example: $n = 3$, $b = 0.1$, $\Gamma_\phi t = 2.5$.
""")
code(r"""
rho, drho = P.engine_state(3, 0.0, 0.1, 2.5, 0, 0)
a = 1.63
S = P.sdf_spin_state(rho, a, "engine"); dS = P.sdf_spin_state(drho, a, "engine")
q1 = P.qfi_eigen(S, dS)
for m in range(1, 6):
    Rm, dRm = S, dS
    for _ in range(m - 1):                                    # product rule for rho^{(x)m}
        Rm, dRm = np.kron(Rm, S), np.kron(dRm, S) + np.kron(Rm, dS)
    qm = P.qfi_eigen(Rm, dRm)
    print(f"  m = {m}: QFI(ρ^⊗m) = {qm:.6f},  m·QFI_1 = {m * q1:.6f}")
    check(11, f"additivity m={m}", qm, m * q1, 1e-10)
print(f"  draft value at a = 1.63: QFI_5 = 6.365599 = 5 × 1.273120 → here 5 × {q1:.6f} = {5 * q1:.6f}")
check(11, "draft F_1 = 1.273120 at a = 1.63", q1, 1.273120, 2e-5)
""")

md(r"""
**Check (b): where $\mathrm{QFI}_\kappa(T) = T^2f(\Gamma T)^2/\mathrm{QCRB}_0$ holds and where it fails.**

At each total noise $\Gamma T$ we compare the engine's best single-shot bound with $\mathrm{QCRB}_0/f(\Gamma T)^2$.
""")
code(r"""
YT = np.array([0.1, 0.5, 1.0, 2.0, 4.0])
cases = [("vacuum, pure cooling", 0, 0.0, 0.3, lambda Y: (0, Y, 0), True),
         ("Fock n=3, weak dephasing", 3, 0.0, 1e-4, lambda Y: (Y, 0, 0), True),
         ("vacuum, cooling + weak-force dephasing (Γ_L)", 0, 0.0, 1e-4, lambda Y: (0.6 * Y, 0.4 * Y, 0.0), True),
         ("Fock n=1, cooling", 1, 0.0, 0.3, lambda Y: (0, Y, 0), False),
         ("squeezed vacuum r=0.5, cooling", 0, 0.5, 0.3, lambda Y: (0, Y, 0), False),
         ("vacuum, n̄=0.5 (Γc=1.5Γ, Γh=0.5Γ)", 0, 0.0, 0.3, lambda Y: (0, 1.5 * Y, 0.5 * Y), False)]
fig, ax = plt.subplots(figsize=(6.8, 4))
for k, (lab, n, r, b, rates, holds) in enumerate(cases):
    ratios = []
    for Y in YT:
        gp, gc, gh = rates(Y); GL = gp + gc - gh
        q, _ = P.engine_min(n, r, b, gp, gc, gh)
        ratios.append(q / (P.Q0(n, r) / P.f(GL) ** 2))
    worst = max(abs(np.array(ratios) - 1))
    print(f"  {lab:38s}: engine / [QCRB_0/f(Γ_L T)²] = " + ", ".join(f"{x:.4f}" for x in ratios))
    if holds: check(11, f"T²f²/QCRB_0 holds: {lab}", worst, 0.0, 1e-4, rel=False)
    else:     check(11, f"T²f²/QCRB_0 FAILS as expected: {lab} (deviation > 5%)", float(worst > 0.05), 1.0, 0, rel=False)
    ax.plot(YT, ratios, "o-", color=COLORS[k], label=lab, ls="-" if holds else "--")
ax.axhline(1, color="k", lw=0.8); ax.set_xlabel(r"total noise $\Gamma_L T$"); ax.set_ylabel(r"engine / $[\mathrm{QCRB}_0/f^2]$")
ax.set_title("Eq. 11 condition: solid = holds, dashed = envelope depends on T", fontsize=10); ax.legend(fontsize=8)
save(fig, "eq11_condition.png")
""")

md(r"""
**Eq. (11b), to keep in the paper: the fixed round length.** The blueprint folds these into Eq. 12, but they
do not follow from it.
$$R(m) = m\frac{f(mx)^2}{f(x)^2},\quad R_{max} = \frac{4x^*}{(1+x^*)^2}\frac{1}{xf(x)^2},\quad m^* = \frac{x^*}{x},\quad m_\times:\ 1-e^{-mx/2} = (1-e^{-x/2})\sqrt m$$

Here $x^* = y^* = 2.5129$; it is renamed to avoid the clash with the readout $y$.

**Check (c).** The vacuum under cooling is exact at any signal size, so the engine's $R(m)$ must sit on the
closed form, including at $b = 0.3$.
""")
code(r"""
fig, ax = plt.subplots(figsize=(6.6, 4))
for k, x in enumerate([0.05, 0.2, 0.6]):
    ms = np.unique(np.round(np.logspace(0, np.log10(max(3, 4 * P.m_cross(x))), 300)).astype(int))
    ax.loglog(ms, [P.R_leaky(m, x) for m in ms], color=COLORS[k], label=f"x = Γt = {x}")
    for m in [2, max(2, round(P.Y_STAR / x)), P.m_cross(x)]:
        qA, _ = P.engine_min(0, 0, 0.3, 0, x, 0); qB, _ = P.engine_min(0, 0, 0.5, 0, m * x, 0)   # QFI_b is b-independent here
        Re = m * qA / qB
        ax.plot(m, Re, "o", ms=7, mfc="white", mec=COLORS[k])
        check("11b", f"engine R(m={m}) at x={x} (Strang residual 2.3e-5)", Re, P.R_leaky(m, x), 5e-5)
    print(f"  x={x}: R_max eq {4 * P.Y_STAR / (1 + P.Y_STAR) ** 2 / (x * P.f(x) ** 2):.3f} at m* = {P.Y_STAR / x:.1f}; m_x = {P.m_cross(x)}")
ax.axhline(1, color="k", lw=0.8); ax.set_xlabel("m"); ax.set_ylabel("R(m)  (> 1: accumulated better)")
ax.set_title("Eq. 11b: lines closed form, markers engine (vacuum, cooling, finite b)", fontsize=10); ax.legend(fontsize=8)
save(fig, "eq11b_R_of_m.png")
check("11b", "m_x(0.2) = 111 (draft)", P.m_cross(0.2), 111, 0)
check("11b", "m_x(0.05) = 1641 (draft)", P.m_cross(0.05), 1641, 0)
""")

md(r"""
### Eq. (12): the fixed budget with dead time $d = \Gamma t_d$ (new)
$$y^*(d) = -2W_{-1}\!\left(-\tfrac{e^{-(1+d)/2}}{2}\right)-1-d,\qquad \frac{\mathrm{Var}(M_{tot})_{min}}{Y_{tot}\mathrm{QCRB}_0} = \frac{(1+d+y^*)^2}{4(y^*+d)},\qquad Y_\times(d) = 2d-4\ln\!\frac{\sqrt2-\sqrt{2-4(\sqrt2-1)e^{-d/2}}}{2e^{-d/2}}$$

**Model (state it in the paper).** Each of the $m$ rounds spends $t_{sig}$ collecting signal and $t_d$ on
reset and readout, so $T_{tot} = m(t_{sig}+t_d)$ and $Y_{tot} = \Gamma T_{tot}$. This holds wherever Eq. 11
holds.

**Proof.**
- With $x = \Gamma t_{sig} = Y_{tot}/m - d$, the bound is
  $\mathrm{Var}(M_{tot}) = \mathrm{QCRB}_0Y_{tot}(x+d)/[4(1-e^{-x/2})^2]$.
- Setting $\partial_x = 0$ gives $e^{x/2} = 1+x+d$. With $w = 1+x+d$ this is
  $(-w/2)e^{-w/2} = -e^{-(1+d)/2}/2$, which is solved by $W_{-1}$.
- At the optimum, $1-e^{-x/2} = (x+d)/(1+x+d)$, which gives the floor.
- Two rounds beat one when $\sqrt2(1-sq) > 1-s^2q$, with $s = e^{-Y/4}$ and $q = e^{d/2}$. This is a quadratic
  in $s$, and its smaller root gives $Y_\times$.
- At $d = 0$ it all reduces to 2.5129, 1.2277 and $4\ln(1+\sqrt2) = 3.5255$.

**Check.** The closed forms against brute-force minimisation, plus an engine spot check of the full
WAIT/SIGNAL → SPLIT → MEASURE chain with dead time.
""")
code(r"""
from scipy.optimize import minimize_scalar
ds = np.linspace(0, 5, 26)
ys, fl, yx, ysb, flb, yxb = [], [], [], [], [], []
for d_ in ds:
    g = lambda x: (x + d_) / (-np.expm1(-x / 2)) ** 2
    xb = minimize_scalar(g, bounds=(1e-6, 60), method="bounded", options={"xatol": 1e-12}).x
    Yb = brentq(lambda Y: P.var_dead(1, Y, d_) - P.var_dead(2, Y, d_), 2 * d_ + 1e-6, 300)
    ys.append(P.ystar_dead(d_)); fl.append(P.var_floor_dead(d_)); yx.append(P.Yx_dead(d_))
    ysb.append(xb); flb.append(g(xb) / 4); yxb.append(Yb)
check(12, "y*(d) closed = brute, max over d ∈ [0,5]", max(abs(np.array(ys) - ysb)), 0.0, 1e-6, rel=False)
check(12, "Var floor closed = brute", max(abs(np.array(fl) / flb - 1)), 0.0, 1e-9, rel=False)
check(12, "Y_x(d) closed = brute", max(abs(np.array(yx) - yxb)), 0.0, 1e-8, rel=False)
check(12, "d = 0: y* = 2.5129", P.ystar_dead(0), 2.512862, 1e-6)
check(12, "d = 0: floor = 1.2277", P.var_floor_dead(0), 1.227704, 1e-6)
check(12, "d = 0: Y_x = 4 ln(1+√2)", P.Yx_dead(0), 4 * np.log(1 + np.sqrt(2)), 1e-12)
# engine: vacuum, pure cooling, d = 1, Y_tot = 12: Var(M_tot)/QCRB_0 = Y^2 q(x) / (m x^2 QCRB_0)
d_, Y = 1.0, 12.0
vals = {}
for m in (1, 2, 3, 4):
    x = Y / m - d_
    q, _ = P.engine_min(0, 0, 0.5, 0, x, 0)
    vals[m] = Y ** 2 * q / (m * x ** 2 * P.Q0(0))
    check(12, f"engine Var(M_tot; m={m}) with dead time d=1, Y=12 (Strang residual 2.3e-5)", vals[m], P.var_dead(m, Y, d_), 5e-5)
print("  engine Var/QCRB_0 by m:", {m: round(v, 4) for m, v in vals.items()}, f"; continuous optimum {Y * P.var_floor_dead(d_):.4f} at {Y / (P.ystar_dead(d_) + d_):.2f} rounds")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(ds, ys, color=COLORS[0], label="y*(d), Eq. 12"); ax[0].plot(ds[::3], np.array(ysb)[::3], "o", mfc="white", mec=COLORS[0], label="brute force")
ax[0].plot(ds, fl, color=COLORS[1], label="Var_min / (Y QCRB_0)"); ax[0].plot(ds[::3], np.array(flb)[::3], "o", mfc="white", mec=COLORS[1])
ax[0].set_xlabel("dead time d = Γ t_d"); ax[0].legend(fontsize=8); ax[0].set_title("optimal round and floor", fontsize=10)
ax[1].plot(ds, yx, color=COLORS[2], label="Y_x(d), Eq. 12"); ax[1].plot(ds[::3], np.array(yxb)[::3], "o", mfc="white", mec=COLORS[2], label="brute force")
ax[1].plot(ds, 2 * ds + 4 * np.log(2 + np.sqrt(2)), ":", color=COLORS[5], lw=1, label="large-d asymptote 2d + 4 ln(2+√2)")
ax[1].set_xlabel("dead time d = Γ t_d"); ax[1].set_ylabel("Γ T_tot"); ax[1].legend(fontsize=8); ax[1].set_title("when two rounds beat one", fontsize=10)
save(fig, "eq12_dead_time.png")
""")

md(r"""
### Eq. (13): Fock states under amplitude damping
$$Y_\times\approx\frac{2\ln2}{y_{n,0}-\tfrac12}\ (\text{fixed }T,\ n\ge1),\qquad m_\times = \left\lceil\frac{16\,\mathrm{QCRB}(x)}{e\,x^2}\right\rceil\ (\text{fixed }t_{sig})$$

**Proof.**
- **Fixed $T$.** With the slope of Eq. 8, $\mathrm{Var}(M;1) = \mathrm{QCRB}_0e^{\lambda Y}$ and
  $\mathrm{Var}(M;2) = 2\,\mathrm{QCRB}_0e^{\lambda Y/2}$. They are equal at $Y = 2\ln2/\lambda$.
- **Fixed $t_{sig}$.** The long shot reaches the floor of Eq. 7, $\mathrm{QCRB}(mx)\to e(mx)^2/16$, so
  repetition wins when $m\,\mathrm{QCRB}(x) < e(mx)^2/16$.

**Check.** Eq. 6 is exact for Fock states under cooling, so it gives the exact boundaries; the engine
confirms one point inside each window. The slope estimate and $m_\times$ are compared with these exact values.
""")
code(r"""
D2 = lambda n, Y: P.var_fock_cool(2, n, Y) / P.var_fock_cool(1, n, Y) - 1      # < 0: two rounds better
for n, refs in [(0, [3.5255]), (1, [0.396, 0.599, 4.745]), (3, [0.131, 0.153, 5.83]), (5, [0.077, 0.133, 6.46])]:
    Ys = np.concatenate([np.linspace(0.01, 0.8, 800), np.linspace(0.8, 8, 720)])
    v = np.array([D2(n, Y) for Y in Ys]); idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    bnds = [brentq(lambda Y: D2(n, Y), Ys[i], Ys[i + 1]) for i in idx]
    print(f"  n = {n}: sign changes at ΓT = " + ", ".join(f"{x:.4f}" for x in bnds) + f"   (draft Table II {refs})")
    for bb, rr in zip(bnds, refs): check(13, f"Table II boundary n={n} (draft rounded)", bb, rr, 5e-4, rel=False)
    if n >= 1:
        check(13, f"slope estimate 2ln2/λ vs exact first boundary, n={n} (estimate, 12% tol)", P.Yx_fock_slope(n), bnds[0], 0.12)
        Ymid = 0.5 * (bnds[1] + bnds[2])
        qe1, _ = P.engine_min(n, 0, 0.3, 0, Ymid, 0); qe2, _ = P.engine_min(n, 0, 0.15, 0, Ymid / 2, 0)
        check(13, f"engine D2 inside the 'one exposure again' window n={n}, ΓT={Ymid:.2f}", 2 * qe2 / qe1 - 1, D2(n, Ymid), 1e-4)
print(f"  n = 0: slope estimate would give {2 * np.log(2) / (P.y_opt0(0) - 0.5):.3f} vs exact 3.5255 → Eq. 13a is n ≥ 1 only")
for n, x, ref in [(0, 0.05, 1641), (1, 0.01, 22788), (1, 0.1, 306), (3, 0.05, 1005), (3, 0.5, 51)]:
    check(13, f"m_x formula n={n} x={x} (draft Table III {ref})", P.m_cross_fock_formula(n, x), P.m_cross_fock_exact(n, x), 0)
""")

md(r"""
**Check (13c): what happens if each protocol uses its best Fock state.** The blueprint's text should say this.
""")
code(r"""
NS = range(0, 6)
Ys = np.linspace(0.02, 7, 350)
fig, ax = plt.subplots(figsize=(6.8, 4))
for k, n in enumerate([0, 1, 3, 5]):
    ax.plot(Ys, [D2(n, Y) for Y in Ys], color=COLORS[k], lw=1.3, label=f"fixed n = {n}")
best = [min(P.var_fock_cool(2, n, Y) for n in NS) / min(P.var_fock_cool(1, n, Y) for n in NS) - 1 for Y in Ys]
ax.plot(Ys, best, color="k", lw=2.4, label="best n ≤ 5 in each protocol")
ax.axhline(0, color="k", lw=0.8); ax.set_ylim(-0.5, 1.2)
ax.set_xlabel(r"total cooling $\Gamma_c T$"); ax.set_ylabel(r"Var(M;2)/Var(M;1) − 1  (< 0: two rounds better)")
ax.set_title("Eq. 13c: fixed-n windows vs best n per protocol", fontsize=10); ax.legend(fontsize=8)
save(fig, "eq13_fock_windows_best_n.png")
cross = Ys[np.where(np.array(best) < 0)[0][0]]
print(f"  with the best n per protocol, two rounds first win at ΓT ≈ {cross:.2f} and never lose again; the best n there is "
      f"{min(NS, key=lambda n: P.var_fock_cool(2, n, cross + 0.05))} (two rounds) / {min(NS, key=lambda n: P.var_fock_cool(1, n, cross + 0.05))} (one exposure)")
check(13, "best-n crossover = vacuum value 3.5255 (grid spacing 0.02)", cross, 3.5255, 0.03, rel=False)
""")

md(r"""
### Eq. (14): the exact weak-force pure-dephasing law, and two new extensions
$$\mathrm{QCRB}(\Gamma_\phi t) = \frac{\mathrm{QCRB}_0(n)}{f(\Gamma_\phi t)^2}\quad(b\to0,\ \text{number-diagonal states})$$

**Proof** (draft §VI H). At $b\to0$ the state $|n\rangle\langle n|$ does not change. Each drive step adds
$\tfrac1N[\hat G,\rho_0]$, which lives only on $j-k = \pm1$. Every later noise step multiplies those entries by
$e^{-\Gamma_\phi\Delta t/2}$. Summing over steps gives $\partial_b\rho = f(\Gamma_\phi t)[\hat G,\rho_0]$, and
both terms of Eq. 3 pick up a factor $f^2$.

**(14b) Mixed noise, Fock state (new).** The thermal channel maps $[\hat G, X]$ to
$e^{-(\Gamma_c-\Gamma_h)\tau/2}[\hat G, \mathcal E_{th}X]$. Inside the $k = 1$ block, dephasing adds the constant
$-\Gamma_\phi/2$. So a contribution injected at time $s$ decays as $e^{-\Gamma_L(t-s)/2}$, and
$$\mathrm{QCRB} = \mathrm{QCRB}_{th}\,\big[f((\Gamma_c-\Gamma_h)t)/f(\Gamma_Lt)\big]^2.$$

**(14c) Any initial state, e.g. squeezed (new).** Without the number-diagonal assumption each coherence keeps
its own rate, $\Delta_{jk} = (j-k)^2$, and the time integral is still elementary:
$$(\partial_b\rho)_{jk} = \sum_l\big[G_{jl}\rho^0_{lk}h(\Delta_{jk},\Delta_{lk}) - \rho^0_{jl}G_{lk}h(\Delta_{jk},\Delta_{jl})\big],\quad h(A,B) = \frac{e^{-xA/2}-e^{-xB/2}}{x(B-A)/2},$$
with $x = \Gamma_\phi t$, $\rho_t = \rho^0\circ e^{-x\Delta/2}$ and $C = \mathrm{Tr}[\hat D\rho_t]$, then Eq. 3.
""")
code(r"""
print("(14) weak force, engine b = 1e-4 vs QCRB_0/f²")
for n in (0, 1, 3, 5):
    for g in (0.1, 1.0, 3.0, 10.0):
        check(14, f"n={n} Γφt={g}", P.engine_min(n, 0, 1e-4, g)[0], P.qcrb_weak(n, g), 5e-5)
print("(14b) mixed noise, Fock, weak force: engine vs Eq. 6 with f(Γ_L)")
for n in (0, 1, 3):
    for (gp, gc, gh) in [(0.5, 0.2, 0.0), (1.0, 0.3, 0.1), (3.0, 1.0, 0.5), (0.2, 1.0, 0.2)]:
        q, a = P.engine_min(n, 0, 1e-4, gp, gc, gh)
        th = P.refined_min(lambda x: P.qcrb_mixed(x, n, gp, gc, gh), P.A_GRID)[0]
        check("14b", f"n={n} (Γφ,Γc,Γh)=({gp},{gc},{gh})", q, th, 5e-5)
""")
code(r"""
print("(14c) squeezed / any state, pure dephasing, weak force: engine vs exact series, and the naive QCRB_0(r)/f²")
fig, ax = plt.subplots(figsize=(6.8, 4))
gs = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0])
for k, (lab, n, r) in enumerate([("Fock n = 1", 1, 0.0), ("squeezed vacuum, sinh²r = 1", 0, np.arcsinh(1.0)), ("squeezed Fock n=1, r = 0.4", 1, 0.4)]):
    d = P.choose_d(n, r, 0)
    while P.squeezed_fock(n, r, d)[-4:] @ P.squeezed_fock(n, r, d)[-4:] > 1e-10: d += 6     # same tail rule as the engine
    rho0 = np.outer(*(2 * [P.squeezed_fock(n, r, d)]))
    ser, engv, naive = [], [], []
    for g in gs:
        s_min = P.min_weak_series(rho0, g)[0]
        ser.append(s_min)
        naive.append(P.Q0(n, r) / P.f(g) ** 2)
        if g in (0.0, 0.1, 0.4, 1.0, 2.0):
            q, _ = P.engine_min(n, r, 1e-4, g, alphas=np.round(np.arange(0.05, 3.0, 0.01), 4)); engv.append((g, q))
            check("14c", f"series = engine, {lab}, Γφt={g}", s_min, q, 5e-5)
    ax.semilogy(gs, ser, color=COLORS[k], label=f"{lab}: exact weak-force series")
    ax.semilogy(gs, naive, ":", color=COLORS[k], lw=1.2)
    ax.semilogy(*zip(*engv), "o", ms=7, mfc="white", mec=COLORS[k])
    print(f"  {lab}: at Γφt = 2 series {ser[-1]:.4f} vs naive QCRB_0(r)/f² {naive[-1]:.4f}  (factor {ser[-1] / naive[-1]:.2f})")
ax.set_xlabel(r"$\Gamma_\phi t_{sig}$"); ax.set_ylabel("min QCRB (b → 0)")
ax.set_title("Eq. 14c: lines exact series, markers engine, dotted = naive QCRB_0(r)/f²", fontsize=10)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
save(fig, "eq14c_squeezed_weak_force.png")
""")

md(r"""
### Eq. (15): strong dephasing — the drive acts as a hot bath and the contrast term revives
$$\Gamma_\beta = \frac{4b^2}{X},\ X\equiv\Gamma_\phi t_{sig},\quad V_m = e^{-2a^2(1+2m\Gamma_\beta)}L_n(4a^2),\quad \mathrm{QFI}_A = m\frac{64a^2V_1^2}{X^2}\Big[1+\frac{16a^2b^2}{1-V_1^2}\Big],\ \mathrm{QFI}_B = \frac{64a^2V_m^2}{X^2}\Big[1+\frac{16a^2m^2b^2}{1-V_m^2}\Big]$$

**Proof** (draft §VI H c–d).
1. For $X\gg1$, eliminate the first coherences adiabatically. The drive then acts as equal heating and
   cooling at rate $4\kappa^2/\Gamma_\phi$: Eq. 5 with $\bar n\to\infty$.
2. This gives the envelope $V$. Its $b$-dependence feeds the contrast term of Eq. 3, while $f\to2/X$ fixes the
   phase term.
3. For protocol B, substitute $X\to mX$, $b\to mb$ and apply the chain rule.

The approximation needs $X\gg4b^2(n+1)$.

**Check.** The single-round engine bound against Eq. 15 as $X/(4b^2(n+1))$ grows. Then $R(m)$ for the first
row of draft Table IV, with each protocol taking its best $n \le 5$.
""")
code(r"""
rows = []; QE = {}
for X in (10.0, 30.0, 100.0, 300.0):
    for b in (0.3, 1.0):
        for n in (0, 5):
            q, _ = P.engine_min(n, 0, b, X, 0, 0, alphas=np.round(np.arange(0.05, 4.5, 0.01), 4))
            qs = 1 / max(P.qfi_strong(a, n, X, b) for a in np.arange(0.05, 4.5, 0.002))
            rows.append((X / (4 * b ** 2 * (n + 1)), q / qs, X, b, n)); QE[(X, b, n)] = q
            print(f"  X={X:5.0f} b={b} n={n}: X/(4b²(n+1)) = {rows[-1][0]:7.1f}  engine {q:.4g}  Eq.15 {qs:.4g}  ratio {q / qs:.3f}")
for (X, b, n, ref) in [(10.0, 0.3, 0, 14.3), (10.0, 0.3, 5, 2.574), (30.0, 1.0, 5, 27.11), (100.0, 0.3, 0, 1107)]:
    q = QE[(X, b, n)]
    check(15, f"engine = 1127 Julia engine, X={X} b={b} n={n} (1127 prints 4 digits)", q, ref, 2e-3)
for (z, ratio, X, b, n) in rows:
    if z > 100: check(15, f"engine/Eq.15 → 1 where X/(4b²(n+1)) = {z:.0f} (X={X}, b={b}, n={n})", ratio, 1.0, 0.05)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for k, n in enumerate((0, 5)):
    for mk, bb in (("o", 0.3), ("s", 1.0)):
        zz = [(z, rt) for (z, rt, X, b_, nn) in rows if nn == n and b_ == bb]
        ax.semilogx(*zip(*sorted(zz)), mk, ms=7, color=COLORS[k], label=f"n = {n}, b = {bb}")
ax.axhline(1, color="k", lw=0.8); ax.set_xlabel(r"$X/(4b^2(n+1))$"); ax.set_ylabel("engine / Eq. 15")
ax.set_title("Eq. 15: validity of the drive-as-hot-bath limit", fontsize=10); ax.legend(fontsize=8)
save(fig, "eq15_strong_validity.png")
""")
code(r"""
# draft Table IV, row 1: X = 300, b = 0.3, best n <= 5 in each protocol; draft R = 1.75, 2.46, 3.71 at m = 2, 3, 5
X, b = 300.0, 0.3
al = np.round(np.arange(0.05, 4.5, 0.01), 4); afine = np.arange(0.05, 4.5, 0.002)
qA = min(P.engine_min(n, 0, b, X, 0, 0, alphas=al)[0] for n in range(6))
for m, ref in [(2, 1.75), (3, 2.46), (5, 3.71)]:
    qBs = [P.engine_min(n, 0, m * b, m * X, 0, 0, alphas=al)[0] for n in range(6)]
    Re = (qA / m) / (min(qBs) / m ** 2)
    FA = max(P.qfi_strong_AB(a, n, X, b, m)[0] for n in range(6) for a in afine)
    FB = max(P.qfi_strong_AB(a, n, X, b, m)[1] for n in range(6) for a in afine)
    print(f"  m = {m}: engine R = {Re:.3f} (best n in B = {int(np.argmin(qBs))}), Eq. 15 R = {FB / FA:.3f}, draft Table IV {ref}")
    check(15, f"Table IV row 1, engine R(m={m})", Re, ref, 0.02)
    check(15, f"Eq. 15 R(m={m}) within 3% of the engine", FB / FA, Re, 0.03)
""")

md(r"""
## Table VIII — the estimation regimes, updated by the checks above

| regime | when | why it is exact | use | checked here |
|---|---|---|---|---|
| Noiseless | Γ = 0 | envelope independent of b | Eq. 6 at Γ = 0; R = m | §0.2, §11b |
| Thermal (cooling, heating) | Γφ = 0; any b, n, r, n̄ | displaced copy of a signal-free state | Eq. 6 with Eq. 11; vacuum + n̄ = 0: Eqs. 11b–12 | §5, §6, §7, §13 |
| **Weak force, any mix of noise, Fock** | M < M_max | k = ±1 coherences decay at Γ_L/2 | **Eq. 14b** (new), Eqs. 11–12 with Γ_L | §14b |
| **Weak force, pure dephasing, any state (squeezed)** | M < M_max | each coherence keeps its rate | **Eq. 14c** (new) | §14c |
| Strong dephasing | X ≫ 1 and X ≫ 4b²(n+1) | coherences eliminated; drive = hot bath | Eq. 15 | §15 |
| Everything else | finite signal at intermediate dephasing; squeezed + dephasing + thermal; finite signal with mixed noise | no closed form | engine, Eq. 10 with Eqs. 2–3 and Eq. 11 | §0.3, §1, §10 |

The draft's closing sentence, "the leaky $m_\times$ bounds the engine crossover from above", is false at
finite signal (1127 cell 26). Remove it.
""")

md("## Summary of all checks")
code(r"""
import collections
print(f"{'eq':>5} | {'check':<78} | {'err':>8} | ok")
for eq, what, got, ref, err, tol, ok in CHECKS:
    print(f"{str(eq):>5} | {what[:78]:<78} | {err:8.1e} | {'ok' if ok else 'FAIL'}")
by = collections.Counter(str(c[0]) for c in CHECKS); bad = [c for c in CHECKS if not c[6]]
print(f"\n{len(CHECKS) - len(bad)} / {len(CHECKS)} checks passed;  per equation: " + ", ".join(f"{k}: {v}" for k, v in by.items()))
for c in bad: print("FAILED:", c)
print("plots written to", PLOT_DIR, ":", sorted(os.listdir(PLOT_DIR)))
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "1226_paper_blueprint_verification.ipynb")
print("written", len(cells), "cells")
