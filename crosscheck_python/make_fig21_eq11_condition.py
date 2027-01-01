"""Fig. 21 (eq11_condition) redrawn with continuous closed-form curves.

Python port of the eq11_condition cell in julia_tools/1226_julia_cells.jl (same cases, style and engine points).
Change: the dashed curves (condition fails) are now drawn from Eq. (6) on a fine Gamma_L T grid instead of straight
lines through five engine points, so the Fock-1 lobe-hop cusp at Gamma_L T ~ 0.50 is resolved. Engine points are kept
as markers. Solid cases obey Eq. (11) exactly (ratio = 1).
Writes plots/1226/eq11_condition.png and plots/1226/paper/eq11_condition.pdf (swapped in for Fig. 21).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paper_lib as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLORS = ["#2E5EAA", "#D1495B", "#2A9D8F", "#E9A03B", "#6C4BA6", "#5C5C5C"]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 6.8, "lines.linewidth": 1.3, "lines.markersize": 4.5, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.pad_inches": 0.02, "mathtext.fontset": "stix",
                     "font.family": "STIXGeneral", "axes.linewidth": 0.7})
W1 = (3.4, 2.5)

YT = [0.1, 0.5, 1.0, 2.0, 4.0]
YG = np.linspace(0.01, 4.0, 400)
# (label, n, r, b, rates(Y) -> (Gphi t, Gc t, Gh t), holds)
cases = [(r"vacuum, cooling", 0, 0.0, 0.3, lambda Y: (0, Y, 0), True),
         (r"Fock 3, weak deph.", 3, 0.0, 1e-4, lambda Y: (Y, 0, 0), True),
         (r"vacuum, cool. + deph. ($\Gamma_L$)", 0, 0.0, 1e-4, lambda Y: (0.6 * Y, 0.4 * Y, 0.0), True),
         (r"Fock 1, cooling", 1, 0.0, 0.3, lambda Y: (0, Y, 0), False),
         (r"sq. vacuum $r=0.5$, cooling", 0, 0.5, 0.3, lambda Y: (0, Y, 0), False),
         (r"vacuum, $\bar n=0.5$", 0, 0.0, 0.3, lambda Y: (0, 1.5 * Y, 0.5 * Y), False)]

fig, ax = plt.subplots(figsize=W1)
for k, (lab, n, r, b, rates, holds) in enumerate(cases):
    q0 = P.min_qcrb_th(n, r, 0.0, 0.0)[0]
    # engine points (as in the Julia cell)
    eng = []
    for Y in YT:
        gp, gc, gh = rates(Y)
        q = P.engine_min(n, r, b, gp, gc, gh)[0]
        eng.append(q / (q0 / P.f(gp + gc - gh) ** 2))
    if holds:
        ax.plot(YG, np.ones_like(YG), "-", color=COLORS[k], lw=2.4 - 0.6 * (k + 1), label=lab)
    else:
        # continuous closed form, Eq. (6) (Gamma_phi = 0 for these cases)
        cf = []
        for Y in YG:
            gp, gc, gh = rates(Y)
            cf.append(P.min_qcrb_th(n, r, gc, gh)[0] / (q0 / P.f(gp + gc - gh) ** 2))
        ax.plot(YG, cf, "--", color=COLORS[k], lw=1.3, label=lab)
    ax.plot(YT, eng, "o", ms=3.5, mfc="white", mec=COLORS[k], mew=1.0)
    print(f"{lab:32s} engine ratios:", ", ".join(f"{x:.4f}" for x in eng))

ax.annotate(r"lobe hop, $a_{opt}$: 1.03$\to$0.31", xy=(0.499, 4.337), xytext=(1.15, 4.15), fontsize=6.3,
            arrowprops=dict(arrowstyle="->", lw=0.6, color="0.3"))
ax.axhline(1, color="k", lw=0.7)
ax.set_xlabel(r"total noise $\Gamma_L T$")
ax.set_ylabel(r"engine $/\,[\mathrm{QCRB}_0/f^2]$")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.3, columnspacing=1.0, handlelength=1.8,
          title="solid: Eq. (11) holds;  dashed: envelope depends on T (Eq. (6));  markers: engine", title_fontsize=6.3)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "plots", "1226", "eq11_condition.png"), dpi=200, bbox_inches="tight")
fig.savefig(os.path.join(ROOT, "plots", "1226", "paper", "eq11_condition.pdf"), bbox_inches="tight",
            metadata={"CreationDate": None})
