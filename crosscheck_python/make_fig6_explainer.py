"""Explainer for Fig. 6 (eq13_fock_windows_best_n): how the black 'best n' curve is built.

(a) one round of length T:  Var(M;1) = QCRB(n, Gc T) for n = 0..5, black = lower envelope min_n.
(b) two rounds of T/2:      Var(M;2) = 2 QCRB(n, Gc T/2), black = lower envelope min_n (n chosen independently).
(c) black = min_n Var(M;2) / min_n Var(M;1) - 1 versus the fixed-n curves Var(M;2;n)/Var(M;1;n) - 1.
Reference points at Gc T = 0.02, 0.1, 0.3, 1, 3 carry the chosen n in each protocol.
Writes plots/1226/fig6_explainer.png and plots/1226/paper/fig6_explainer.pdf.
"""
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import paper_lib as P

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 6.8, "lines.linewidth": 1.1, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.pad_inches": 0.03, "mathtext.fontset": "stix",
                     "font.family": "STIXGeneral", "axes.linewidth": 0.7})
# same colours as Fig. 6 for n = 0, 1, 3, 5; n = 2, 4 added
NCOL = {0: "#2E5EAA", 1: "#D1495B", 2: "#6C4BA6", 3: "#2A9D8F", 4: "#8C8C8C", 5: "#E9A03B"}
NS = range(6)
REF = [0.02, 0.1, 0.3, 1.0, 3.0]

Ys = np.geomspace(0.01, 7.0, 1400)
V1 = np.array([[P.var_fock_cool(1, n, Y) for Y in Ys] for n in NS])
V2 = np.array([[P.var_fock_cool(2, n, Y) for Y in Ys] for n in NS])
best1, best2 = V1.min(axis=0), V2.min(axis=0)
black = best2 / best1 - 1


def ref_vals(Y):
    v1 = [P.var_fock_cool(1, n, Y) for n in NS]
    v2 = [P.var_fock_cool(2, n, Y) for n in NS]
    return int(np.argmin(v1)), min(v1), int(np.argmin(v2)), min(v2)


refs = [(Y, *ref_vals(Y)) for Y in REF]
for Y, n1, b1, n2, b2 in refs:
    print(f"Gc T={Y}: 1 round n={n1} Var={b1:.4f} | 2 rounds n={n2} Var={b2:.4f} | black={b2 / b1 - 1:+.4f}")

fig, ax = plt.subplots(3, 1, figsize=(4.6, 9.0), sharex=True)
for k, (V, best, title, idx) in enumerate([(V1, best1, r"(a) one round of length $T$", 2),
                                           (V2, best2, r"(b) two rounds of length $T/2$", 4)]):
    a = ax[k]
    for n in NS:
        a.plot(Ys, V[n], color=NCOL[n], lw=0.9, label=rf"$n={n}$")
    a.plot(Ys, best, color="k", lw=2.2, alpha=0.85, zorder=3, label=r"lowest over $n$")
    for r in refs:
        a.plot(r[0], r[idx], "o", ms=5.5, mfc="white", mec="k", mew=1.2, zorder=4)
        a.annotate(rf"$n={r[idx - 1]}$", (r[0], r[idx]), xytext=(0, -12), textcoords="offset points",
                   ha="center", fontsize=7)
    a.set_yscale("log")
    a.set_ylim(0.2, 12)
    a.set_ylabel(r"Var$(M;%d)$" % (k + 1))
    a.set_title(title, loc="left", fontsize=8.5)
ax[0].legend(ncol=4, loc="upper left", fontsize=6.5)

c = ax[2]
for n in (0, 1, 3, 5):
    D = V2[n] / V1[n] - 1
    c.plot(Ys, D, color=NCOL[n], lw=0.8, alpha=0.75, label=rf"same $n={n}$ in both")
c.plot(Ys, black, color="k", lw=2.2, zorder=3, label=r"$\min_n$Var$(M;2)\,/\,\min_n$Var$(M;1)-1$")
c.axhline(0, color="k", lw=0.7)
c.axhline(1, color="k", lw=0.7, ls=":")
c.text(0.0115, 1.03, r"noiseless limit $+1$: one exposure gets $T^2$, two get $2(T/2)^2$", fontsize=6.5)
c.axhspan(0, 1.3, color="#2E5EAA", alpha=0.05, lw=0)
c.axhspan(-0.5, 0, color="#D1495B", alpha=0.06, lw=0)
c.text(0.0115, 0.04, r"$\uparrow$ one long exposure better", ha="left", fontsize=6.8, color="#2E5EAA")
c.text(0.0115, -0.1, r"$\downarrow$ two rounds better", ha="left", fontsize=6.8, color="#D1495B")
offs = [(4, 10), (0, 10), (0, -26), (0, 12), (-6, 14)]
for (Y, n1, b1, n2, b2), o in zip(refs, offs):
    d = b2 / b1 - 1
    c.plot(Y, d, "o", ms=5.5, mfc="white", mec="k", mew=1.2, zorder=4)
    c.annotate(rf"$n_1={n1},\ n_2={n2}$" + "\n" + rf"${b2:.3f}/{b1:.3f}-1={d:+.2f}$", (Y, d), xytext=o,
               textcoords="offset points", ha="center", fontsize=6.2,
               bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.75", lw=0.5))
yc = 3.5255
c.plot(yc, 0, "kx", ms=5)
c.annotate(r"vacuum crossover 3.53", (yc, 0), xytext=(-8, -16), textcoords="offset points", ha="right", fontsize=6.5)
c.set_ylim(-0.5, 1.3)
c.set_xscale("log")
c.set_xlim(0.01, 7)
c.set_xlabel(r"total cooling $\Gamma_c T$ (log scale)")
c.set_ylabel(r"Var$(M;2)/$Var$(M;1)-1$")
c.set_title(r"(c) black = (b) envelope / (a) envelope $-\,1$; $n$ chosen separately", loc="left", fontsize=8.5)
c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.4)

fig.tight_layout(h_pad=0.8)
os.makedirs(os.path.join(ROOT, "plots/1226/paper"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "plots/1226/fig6_explainer.png"), dpi=220)
fig.savefig(os.path.join(ROOT, "plots/1226/paper/fig6_explainer.pdf"))
print("saved")
