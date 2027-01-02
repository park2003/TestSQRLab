"""Finite-signal figure (julia_T4_finite_signal) redrawn as a clean force sweep at fixed Gamma_phi t = 0.1.

Panels: b = 1e-3 (reference: all n on the leaky law), 0.03, 0.1, 0.2; pure dephasing, n = 0, 1, 3.
R(m) = m QCRB(n; b, x) / QCRB(n; m b, m x) from the engine (QCRB_A / QCRB_B, > 1: one exposure better).
The old panel (d) (1104 rates with cooling + heating) is dropped: its deviation is dominated by the thermal
breakdown of Eq. (11) (Fock lobe hops, nbar > 0), not by the finite force.
Writes plots/1226/julia_T4_finite_signal.png and plots/1226/paper/julia_T4_finite_signal.pdf (swapped in) and data/1226/fig_T4_bsweep_engine.csv.
"""
import os, csv, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paper_lib as P

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7, "lines.linewidth": 1.3, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.pad_inches": 0.03, "mathtext.fontset": "stix",
                     "font.family": "STIXGeneral", "axes.linewidth": 0.7})
NCOL = {0: "#2E5EAA", 1: "#E9A03B", 3: "#D1495B"}   # as the Julia figure (NCOL[1, 2, 4])
X = 0.1
ROWS = [(1e-3, 70, None),
        (0.03, 70, ((9.11, 35), (7.60, 18), (6.37, 12))),
        (0.1, 70, ((6.42, 18), (4.92, 8), (3.88, 8))),
        (0.2, 30, ((4.93, 8), (3.59, 5), (2.93, 5)))]


def job(args):
    n, b, m = args
    return args, P.engine_min(n, 0.0, m * b, m * X)[0]


def R_leaky(m, x):
    return m * P.f(m * x) ** 2 / P.f(x) ** 2


if __name__ == "__main__":
    # rows b = 0.03, 0.1, 0.2 reuse the Julia engine run (data/1226/fig_T4_engine.csv, rows 1-3; same engine);
    # only the b = 1e-3 reference row is new (small accumulated force, cheap).
    old = list(csv.DictReader(open(os.path.join(ROOT, "data/1226/fig_T4_engine.csv"))))
    Q = {(int(d["n"]), float(d["b"]), int(d["m"])): float(d["qcrb_engine"]) for d in old if float(d["b"]) in (0.03, 0.1, 0.2) and float(d["Gc_t"]) == 0.0}
    jobs = [(n, 1e-3, m) for n in (0, 1, 3) for m in range(1, 71)]
    Q.update(dict(map(job, jobs)))
    # spot-check: recompute a few shared low-force points in Python against the Julia values
    chk = [(0, 0.03, 10), (3, 0.03, 20), (1, 0.1, 10), (3, 0.2, 5)]
    print("Python engine vs Julia CSV:", ", ".join(f"{abs(job(c)[1] / Q[c] - 1):.1e}" for c in chk))
    out = os.path.join(ROOT, "data/1226/fig_T4_bsweep_engine.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["b", "Gphi_t", "n", "m", "qcrb_engine", "R", "R_leaky"])
        for (n, b, m), q in sorted(Q.items(), key=lambda t: (t[0][1], t[0][0], t[0][2])):
            w.writerow([b, X, n, m, q, m * Q[(n, b, 1)] / q, R_leaky(m, X)])

    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6), sharey=True)
    axs = axs.ravel()
    for k, (b, M, draft) in enumerate(ROWS):
        ax = axs[k]; ms = np.arange(1, M + 1)
        ax.plot(ms, R_leaky(ms, X), "k--", lw=1.0, label=r"leaky law ($\kappa\to0$)")
        for j, n in enumerate((0, 1, 3)):
            R = np.array([m * Q[(n, b, 1)] / Q[(n, b, m)] for m in ms]); i = R.argmax()
            ax.plot(ms, R, color=NCOL[n], lw=1.4, label=rf"engine, $n={n}$")
            ax.plot(ms[i], R[i], "o", color=NCOL[n], ms=4)
            if draft:
                ax.plot(draft[j][1], draft[j][0], "x", color="k", ms=5, mew=1.0)
            dev5 = 1 - R[4] / R_leaky(5, X)
            print(f"b={b:g} n={n}: Rmax={R[i]:.2f} at m={ms[i]}, 1-R/Rleaky at m=5: {dev5:.4f}, at m=25: "
                  + (f"{1 - R[24] / R_leaky(25, X):.4f}" if M >= 25 else "-"))
        ax.axhline(1, color="#8C8C8C", lw=0.7); ax.set_xlim(0, 72)
        if M < 70: ax.plot(np.arange(M, 71), R_leaky(np.arange(M, 71), X), "k--", lw=1.0)
        lab = rf"$\Gamma_\phi t=0.1,\ b={b:g}$" + ("  (reference)" if b < 0.01 else "")
        ax.text(0.03, 0.95, lab, transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
        if k >= 2: ax.set_xlabel(r"rounds $m$")
        if k % 2 == 0: ax.set_ylabel(r"$R(m)=\mathrm{QCRB}_A/\mathrm{QCRB}_B$")
        ax.text(-0.13 if k % 2 == 0 else -0.06, 1.02, "(" + "abcd"[k] + ")", transform=ax.transAxes, fontsize=9, fontweight="bold")
    axs[1].plot([], [], "kx", label="draft Table IV")
    h, l = axs[1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.savefig(os.path.join(ROOT, "plots/1226/julia_T4_finite_signal.png"), dpi=220)
    fig.savefig(os.path.join(ROOT, "plots/1226/paper/julia_T4_finite_signal.pdf"))
