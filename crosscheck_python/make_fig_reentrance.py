"""Re-entrance of high Fock states under strong dephasing (finite b, hot bath).

Two paper figures (style of julia_tools/nb_setup.jl):
  new_reentrance_map.pdf    (a) best Fock state n* <= 5 over (Gamma_phi t, Gamma_h t), hot bath Gamma_c = Gamma_h, b = 1;
                            (b) gain of n* over the vacuum in dB. Data: data/1226/fig_P8_engine_maps.csv (map P6, the
                            Julia engine run of 1226_julia_paper_figures.ipynb). Markers 1-3 = Wigner snapshots.
  new_reentrance_wigner.pdf Wigner functions of the motional state after the noisy signal (before the readout) for
                            n = 0..4 at the three markers (Gamma_h t = 0.003; Gamma_phi t = 0.01, 4, 300), from the Python
                            port of the same engine (paper_lib.engine_state). Successor of 1121_dephasing_reentrance P7.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import qutip
import paper_lib as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLORS = ["#2E5EAA", "#D1495B", "#2A9D8F", "#E9A03B", "#6C4BA6", "#5C5C5C"]
NCOL = ["#2E5EAA", "#E9A03B", "#2A9D8F", "#D1495B", "#6C4BA6", "#8C6D5A"]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 6.8, "lines.linewidth": 1.3, "lines.markersize": 4.5, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.pad_inches": 0.02, "mathtext.fontset": "stix",
                     "font.family": "STIXGeneral", "axes.linewidth": 0.7})
W2 = (6.9, 2.5)


def save(fig, name):
    fig.savefig(os.path.join(ROOT, "plots", "1226", name + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(ROOT, "plots", "1226", "paper", name + ".pdf"), bbox_inches="tight",
                metadata={"CreationDate": None})
    plt.close(fig)


def panel_labels(axs, x=-0.17, y=1.0):
    for k, ax in enumerate(axs):
        ax.text(x, y, f"({chr(97 + k)})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


# ---------------------------------------------------------------- map from the Julia engine run (P6)
d = pd.read_csv(os.path.join(ROOT, "data", "1226", "fig_P8_engine_maps.csv"))
d = d[d["map"] == "P6"]
gps = np.sort(d.Gphi_t.unique()); ghs = np.sort(d.Gh_t.unique())
Q = np.zeros((len(ghs), len(gps), 6))
for _, row in d.iterrows():
    Q[int(row.iy) - 1, int(row.ix) - 1] = [row[f"q_n{k}"] for k in range(6)]
NS = Q.argmin(axis=2)
GAIN = 10 * np.log10(Q[:, :, 0] / Q.min(axis=2))

MARK_GH = 0.003
MARKS = [(0.01, "1"), (4.0, "2"), (300.0, "3")]
B = 1.0

fig, ax = plt.subplots(1, 2, figsize=W2)
m0 = ax[0].pcolormesh(gps, ghs, NS, cmap=mcolors.ListedColormap(NCOL), vmin=-0.5, vmax=5.5, shading="nearest",
                      rasterized=True)
m1 = ax[1].pcolormesh(gps, ghs, GAIN, cmap="magma", vmin=0, shading="nearest", rasterized=True)
for k, a in enumerate(ax):
    a.set_xscale("log"); a.set_yscale("log"); a.grid(False)
    a.set_xlabel(r"dephasing $\Gamma_\phi t_{sig}$")
    a.set_ylabel(r"hot bath $\Gamma_h t_{sig}=\Gamma_c t_{sig}$")
    # signal-induced heating of the strong-dephasing limit, Gamma_beta t = 4 b^2/(Gamma_phi t), equal to the bath heating
    xx = np.array([4.0, gps[-1]])
    a.plot(xx, 4 * B ** 2 / xx, color="w", ls="--", lw=0.9)
    for gx, lab in MARKS:
        a.plot(gx, MARK_GH, "o", ms=9, mfc="w", mec="k", mew=0.8, clip_on=False, zorder=5)
        a.text(gx, MARK_GH, lab, ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=6, clip_on=False)
    a.set_xlim(gps[0], gps[-1]); a.set_ylim(ghs[0], ghs[-1])
cb0 = fig.colorbar(m0, ax=ax[0], ticks=range(6), pad=0.02); cb0.set_label(r"best Fock state $n^*$", fontsize=7.5)
cb1 = fig.colorbar(m1, ax=ax[1], pad=0.02); cb1.set_label(r"gain of $n^*$ over vacuum (dB)", fontsize=7.5)
panel_labels(ax)
fig.tight_layout()
save(fig, "new_reentrance_map")

# ---------------------------------------------------------------- Wigner snapshots after the noisy signal
xv = np.linspace(-5, 5, 161)
NV = range(5)
rows = []
for gx, lab in MARKS:
    row = []
    for n in NV:
        rho, drho = P.engine_state(n, 0.0, B, gx, MARK_GH, MARK_GH)
        q = P.engine_min(n, 0.0, B, gx, MARK_GH, MARK_GH)[0]
        W = qutip.wigner(qutip.Qobj(rho), xv, xv)
        neg = (np.abs(W).sum() * (xv[1] - xv[0]) ** 2 - 1) / 2       # Wigner negativity volume
        row.append((W, q, neg))
    rows.append(row)
    print(f"marker {lab}: Gphi t = {gx}: QCRB n=0..4 =", [f"{r[1]:.3g}" for r in row])

fig, axs = plt.subplots(3, 5, figsize=(6.9, 4.4))
vmax = max(np.abs(W).max() for row in rows for W, _, _ in row)
for i, ((gx, lab), row) in enumerate(zip(MARKS, rows)):
    qs = [q for _, q, _ in row]; best = int(np.argmin(qs))
    for j, (W, q, neg) in enumerate(row):
        a = axs[i, j]
        a.imshow(W.T if False else W, origin="lower", extent=(-5, 5, -5, 5), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values(): s.set_visible(True); s.set_linewidth(1.6 if j == best else 0.4)
        a.set_title(f"$n={j}$: QCRB {q:.3g}" + ("  (best)" if j == best else ""), fontsize=6.3,
                    fontweight="bold" if j == best else "normal")
        a.text(0.04, 0.04, f"neg {abs(neg):.2f}", transform=a.transAxes, fontsize=5.5, color="0.25")
    gb = 4 * B ** 2 / gx
    sub = "weak dephasing" if gx < 1 else f"$\\Gamma_\\beta t={gb:.3g}$"
    axs[i, 0].set_ylabel(f"({lab}) $\\Gamma_\\phi t={gx:g}$\n" + sub, fontsize=7)
fig.tight_layout(h_pad=0.6, w_pad=0.3)
save(fig, "new_reentrance_wigner")

# numbers quoted in the caption
for gx, lab in MARKS:
    ix = int(np.argmin(abs(gps - gx))); iy = int(np.argmin(abs(ghs - MARK_GH)))
    print(f"map cell near marker {lab}: Gphi t={gps[ix]:.3g}, Gh t={ghs[iy]:.3g}, n*={NS[iy, ix]}, gain={GAIN[iy, ix]:.2f} dB")
print("max gain on map: %.1f dB" % GAIN.max())
