"""Fig. 2 (eq07_readout_and_floor) with panel (a) extended to Gamma_c t_sig = 2.

Python port of the Fig. 2 cell in julia_tools/1226_julia_cells.jl (same style, colours and sizes as nb_setup.jl).
Panel (a): n = 3, r = 0, nbar = 0 (pure cooling). Grey = one Eq. (7) root per Laguerre lobe, blue = global optimum,
markers = engine argmin at b = 0.5, dotted = large-Gamma t limit a_opt -> 1/(2 sqrt(2 nbar + 1)) = 0.5.
Panel (b): unchanged from the Julia cell.
Writes plots/1226/paper/eq07_readout_and_floor.pdf and plots/1226/eq07_readout_and_floor.png.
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
W2 = (6.9, 2.5)


def panel_labels(axs, x=-0.17, y=1.0):
    for k, ax in enumerate(axs):
        ax.text(x, y, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


n, r = 3, 0.0
gts = np.linspace(0.0, 2.0, 101)
fig, ax = plt.subplots(1, 2, figsize=W2)

# (a) lobe roots, global optimum, engine markers, large-Gamma t limit
roots_a = [[P.a_from_y(y, r, g, 0.0) for y in P.readout_roots(n, P.gamma_eff(r, g, 0.0))] for g in gts]
for lobe in range(n + 1):
    ax[0].plot(gts, [ra[lobe] if len(ra) > lobe else np.nan for ra in roots_a], color=COLORS[5], lw=0.8, alpha=0.6)
a_cf = np.array([P.min_qcrb_th(n, r, g, 0.0)[1] for g in gts])
ax[0].plot(gts, a_cf, color=COLORS[0], lw=1.8, label="global optimum, Eq. (7)")
g_eng = gts[::6]
a_eng, worst = [], 0.0
for g in g_eng:
    q, a = P.engine_min(n, r, 0.5, 0.0, g, 0.0)[:2]
    a_eng.append(a)
    worst = max(worst, abs(q / P.min_qcrb_th(n, r, g, 0.0)[0] - 1))
ax[0].plot(g_eng, a_eng, "o", mfc="white", mec=COLORS[1], label=r"engine argmin, $b=0.5$")
ax[0].axhline(0.5, color="k", ls=":", lw=0.9, label=r"$\Gamma t\to\infty$: $a_{opt}\to 1/(2\sqrt{2\bar n+1})$")
ax[0].set_xlabel(r"$\Gamma_c t_{sig}$")
ax[0].set_ylabel(r"$a_{opt}$")
ax[0].legend(loc="upper right")

# (b) unchanged: min QCRB / (Gamma t)^2 approaching the floor e(2 nbar + 1)/16
gts2 = 10 ** np.linspace(-1, 1.7, 40)
for k, (nn, nbar) in enumerate([(0, 0.0), (3, 0.0), (0, 0.5), (3, 0.5)]):
    ratio = [P.min_qcrb_th(nn, 0.0, G * (nbar + 1), G * nbar)[0] / G ** 2 for G in gts2]
    ax[1].loglog(gts2, ratio, color=COLORS[k], label=rf"$n={nn},\ \bar n={nbar}$")
    ax[1].axhline(np.e * (2 * nbar + 1) / 16, color=COLORS[k], ls=":", lw=0.9)
ax[1].set_xlabel(r"$\Gamma t_{sig}$  ($\Gamma=\Gamma_c-\Gamma_h$)")
ax[1].set_ylabel(r"min QCRB$/(\Gamma t)^2$")
ax[1].legend(loc="lower right", title=r"dotted: $e(2\bar n+1)/16$", title_fontsize=6.8)
panel_labels(ax)
fig.tight_layout()

out_pdf = os.path.join(ROOT, "plots", "1226", "paper", "eq07_readout_and_floor.pdf")
out_png = os.path.join(ROOT, "plots", "1226", "eq07_readout_and_floor.png")
fig.savefig(out_png, dpi=200, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight", metadata={"CreationDate": None})

hops = [gts[i] for i in range(1, len(gts)) if abs(a_cf[i] - a_cf[i - 1]) > 0.2]
print("node hops near Gamma_c t =", [round(h, 2) for h in hops])
print("a_opt at Gamma_c t = 1, 2:", round(float(np.interp(1, gts, a_cf)), 3), round(float(a_cf[-1]), 3))
print("worst engine/Eq.7 QCRB mismatch:", worst)
