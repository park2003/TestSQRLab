# %% [markdown]
# # 1226 — Clean PDF versions of the four Julia figures linked from the paper
#
# | old PNG | new PDF (`plots/1226/paper/`) | source |
# |---|---|---|
# | `plots/1125/1125_R1_crossover_and_budget.png` | `julia_R1_crossover_budget.pdf` | 1125 cells 15, 19 (closed form) + engine checks |
# | `plots/1121/dephasing_P8_master_validation.png` | `julia_P8_master_validation.pdf` | 1121 P1/P6 maps + QuantumOptics check |
# | `plots/1121/dephasing_P4_phase_vs_contrast_fom.png` | `julia_P4_contrast_fom.pdf` | 1121 P4 (closed form) |
# | `plots/1127/1127_T4_finite_signal.png` | `julia_T4_finite_signal.pdf` | 1127 cell 14 (engine) |
#
# The figures have no titles, use the paper palette and the (a), (b) panel labels, and are drawn at their printed
# width. Engine data are recomputed with the paper settings (30 Strang steps per unit $\Gamma t$, adaptive cutoff,
# exact Laguerre readout, refined $\alpha$) and saved to `data/1226/fig_*.csv`, so each figure can be redrawn without
# rerunning the simulations (the last cell does that).

# %%
include(joinpath(@__DIR__, "julia_tools", "nb_setup.jl"))
using QuantumOptics
const mcolors = PyPlot.matplotlib.colors
const NCOL = ["#2E5EAA", "#E9A03B", "#2A9D8F", "#D1495B", "#6C4BA6", "#8C6D5A"]     # n = 0…5 (paper palette + one brown)
readcsv(name) = (ls = readlines(joinpath(DATA_DIR, name)); [strip.(split(l, ','), '"') for l in ls[2:end]])

# %% [markdown]
# ## R1 — crossover and budget (pure dephasing, $\kappa \to 0$; exact)
# (a) $\log_{10}R(m)$ over the noise per round $x$ and the number of rounds $m$, the paper's integer crossover
# $m_\times(x)$ (first $m$ at which repetition wins), the peak $m^* \approx x^*/x$, and $x_{never} = 2\ln(1+\sqrt2)$.
# Engine checks ($n = 0, 1, 3, 5$, per-round $b = 10^{-7}$): $R(m_\times - 1) \ge 1 > R(m_\times)$.
# (b) The optimal number of rounds for a fixed budget $Y = \Gamma_L T$.

# %%
xa = [0.05, 0.1, 0.3, 0.6, 1.0, 1.5]
casesR1 = [(x, n) for x in xa for n in (0, 1, 3, 5)]
β0 = 1e-7
R_eng(m, n, x) = m * Q(n, β0, x, 0.0, 0.0) / Q(n, m * β0, m * x, 0.0, 0.0)
t = @elapsed resR1 = tmap(c -> (mx = m_cross(c[1]); (R_eng(mx - 1, c[2], c[1]), R_eng(mx, c[2], c[1]))), casesR1)
okR1 = count(r -> r[1] >= 1 > r[2], resR1)
@printf("engine confirms the integer crossover in %d / %d cases (%.0f s)\n", okR1, length(casesR1), t)
write_csv("fig_R1_engine_checks.csv", ["x", "n", "m_cross", "R_engine_m_cross_minus_1", "R_engine_m_cross"],
          [(c[1], c[2], m_cross(c[1]), r[1], r[2]) for (c, r) in zip(casesR1, resR1)])

function draw_R1()
    chk = readcsv("fig_R1_engine_checks.csv")
    xg = 10 .^ range(-3, log10(3), length=260); mg = 10 .^ range(0, 5.3, length=260)
    LR = [log10(R_leaky(m, x)) for m in mg, x in xg]
    fig, ax = subplots(1, 2, figsize=(W2[1], 2.7))
    mesh = ax[1].pcolormesh(xg, mg, LR, cmap="PuOr_r", vmin=-2.5, vmax=2.5, shading="nearest", rasterized=true)
    cb = fig.colorbar(mesh, ax=ax[1], pad=0.02); cb.set_label(L"$\log_{10}R(m)$  ($>0$: one exposure better)", fontsize=7.5)
    xs = filter(<(X_NEVER), xg)
    ax[1].step(xs, m_cross.(xs), where="mid", color="k", lw=1.5, label=L"crossover $m_\times(x)$")
    ax[1].plot(xs, m_peak.(xs), "--", color="k", lw=1.0, label=L"peak $m^*\approx x^*/x$")
    ax[1].axvline(X_NEVER, color="k", ls=":", lw=1.0)
    ax[1].text(X_NEVER * 0.9, 2e4, L"$x_{never}$", ha="right", fontsize=7)
    xc = unique(parse.(Float64, first.(chk)))
    ax[1].plot(xc, m_cross.(xc), "o", ms=4.5, mfc="white", mec="k", mew=1.0, label="engine check")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_ylim(1, mg[end]); ax[1].grid(false)
    ax[1].set_xlabel(L"noise per round $x=\Gamma_L t_{sig}$"); ax[1].set_ylabel(L"rounds $m$")
    ax[1].legend(loc="lower left", fontsize=6.3)
    Yg = range(0.05, 40, length=2000)
    ax[2].step(Yg, m_opt_budget.(Yg), where="post", color=COLORS[1], lw=1.6, label=L"$m_{opt}(Y)$, exact")
    ax[2].plot(Yg, Yg ./ Y_STAR, "--", color=COLORS[6], lw=1.0, label=L"continuous optimum $Y/x^*$")
    for m in 1:3
        Yb = Y_boundary(m)
        ax[2].annotate(@sprintf("\$Y_%d=%.3f\$", m, Yb), (Yb, m + 0.5), xytext=(5, -3), textcoords="offset points", fontsize=6.5)
    end
    ax[2].set_xlabel(L"total budget $Y=\Gamma_L T$"); ax[2].set_ylabel(L"optimal rounds $m_{opt}$"); ax[2].legend(loc="upper left")
    panel_labels!(ax; x=-0.2); fig.tight_layout(); save_fig(fig, "julia_R1_crossover_budget")
end
draw_R1()

# %% [markdown]
# ## P4 — phase and contrast figures of merit ($V_n = e^{-2\alpha^2}L_n(4\alpha^2)$, closed form)

# %%
function draw_P4()
    αf = collect(0.01:0.002:4.0)
    Vn(α, n) = exp(-2α^2) * laguerre(n, 4α^2)
    fig, ax = subplots(1, 2, figsize=W2)
    for n in 0:4
        ax[1].plot(αf, [α^2 * Vn(α, n)^2 for α in αf], color=NCOL[n+1], label="\$n=$n\$")
        ax[2].plot(αf, [16α^4 * Vn(α, n)^2 / max(1 - Vn(α, n)^2, 1e-300) for α in αf], color=NCOL[n+1], label="\$n=$n\$")
    end
    ax[1].set_xlim(0, 2.5); ax[2].set_xlim(0, 4)
    ax[1].set_ylabel(L"phase term $\alpha^2V_n^2$"); ax[2].set_ylabel(L"contrast term $16\alpha^4V_n^2/(1-V_n^2)$")
    for a in ax; a.set_xlabel(L"readout displacement $\alpha$"); end
    ax[1].legend(loc="upper left")
    panel_labels!(ax); fig.tight_layout(); save_fig(fig, "julia_P4_contrast_fom")
end
draw_P4()

# %% [markdown]
# ## T4 — finite-signal advantage of one accumulated exposure (1127 cell 14)
# $R(m) = m\,\mathrm{QCRB}(b, x)/\mathrm{QCRB}(mb, mx)$ from the engine for $n = 0, 1, 3$. Crosses: the draft's
# Table IV values; dots: the engine maximum; dashed: the leaky law ($\kappa\to0$).

# %%
rowsT4 = [("\$\\Gamma_\\phi t=0.1,\\ b=0.001\$ (reference)", 0.001, 0.1, 0.0, 0.0, 70, nothing),
          ("\$\\Gamma_\\phi t=0.1,\\ b=0.03\$", 0.03, 0.1, 0.0, 0.0, 70, ((9.11, 35), (7.60, 18), (6.37, 12))),
          ("\$\\Gamma_\\phi t=0.1,\\ b=0.1\$", 0.1, 0.1, 0.0, 0.0, 70, ((6.42, 18), (4.92, 8), (3.88, 8))),
          ("\$\\Gamma_\\phi t=0.1,\\ b=0.2\$", 0.2, 0.1, 0.0, 0.0, 30, ((4.93, 8), (3.59, 5), (2.93, 5)))]
# (the old 1104-rates row with cooling + heating was dropped: its deviation is thermal, not finite-force)
jobsT4 = [(r, n, m) for r in eachindex(rowsT4) for n in (0, 1, 3) for m in 1:rowsT4[r][6]]
jobsT4 = jobsT4[sortperm([-rowsT4[j[1]][2] * j[3] for j in jobsT4])]
t = @elapsed vT4 = tmap(j -> (r = rowsT4[j[1]]; Q(j[2], j[3] * r[2], j[3] * r[3], j[3] * r[4], j[3] * r[5])), jobsT4)
QT4 = Dict(zip(jobsT4, vT4))
write_csv("fig_T4_engine.csv", ["row", "b", "Gphi_t", "Gc_t", "Gh_t", "n", "m", "qcrb_engine", "R"],
          sort([(r, rowsT4[r][2], rowsT4[r][3], rowsT4[r][4], rowsT4[r][5], n, m, QT4[(r, n, m)], m * QT4[(r, n, 1)] / QT4[(r, n, m)])
                for (r, n, m) in jobsT4]))
@printf("%d engine runs in %.0f s\n", length(jobsT4), t)
for (r, row) in enumerate(rowsT4), (j, n) in enumerate((0, 1, 3))
    row[7] === nothing && continue
    Rs = [m * QT4[(r, n, 1)] / QT4[(r, n, m)] for m in 1:row[6]]; k = argmax(Rs)
    @printf("  row %d n=%d: engine R_max = %.2f at m = %d   (draft %.2f at m = %d, scanned on a coarse m grid)\n", r, n, Rs[k], k, row[7][j]...)
end

function draw_T4()
    dat = readcsv("fig_T4_engine.csv")
    fig, axs = subplots(2, 2, figsize=(W2[1], 4.4), sharey=true)
    axs = permutedims(axs)[:]
    for (r, row) in enumerate(rowsT4)
        ax = axs[r]; ms = 1:row[6]
        ax.plot(ms, R_leaky.(ms, row[3] + row[4] - row[5]), "k--", lw=1.0, label=L"leaky law ($\kappa\to0$)")
        for (j, n) in enumerate((0, 1, 3))
            sel = [d for d in dat if parse(Int, d[1]) == r && parse(Int, d[6]) == n]
            m = parse.(Int, getindex.(sel, 7)); R = parse.(Float64, getindex.(sel, 9)); p = sortperm(m); m, R = m[p], R[p]
            k = argmax(R)
            ax.plot(m, R, color=NCOL[[1, 2, 4][j]], lw=1.4, label="engine, \$n=$n\$"); ax.plot(m[k], R[k], "o", color=NCOL[[1, 2, 4][j]], ms=4)
            row[7] === nothing || ax.plot(row[7][j][2], row[7][j][1], "x", color="k", ms=5, mew=1.0)
        end
        ax.axhline(1, color=COLORS[6], lw=0.7)
        ax.text(0.03, 0.95, row[1], transform=ax.transAxes, ha="left", va="top", fontsize=7)
        r > 2 && ax.set_xlabel(L"rounds $m$")
        r % 2 == 1 && ax.set_ylabel(L"$R(m)=\mathrm{QCRB}_A/\mathrm{QCRB}_B$")
    end
    axs[1].plot([], [], "kx", label="draft Table IV")
    h, l = axs[1].get_legend_handles_labels()
    panel_labels!(axs; x=-0.14); fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, frameon=false)
    save_fig(fig, "julia_T4_finite_signal")
end
draw_T4()

# %% [markdown]
# ## P8 — best Fock state maps and their master-equation validation (1121 P1, P6, P8)
# P1: best $n \le 5$ over $(\Gamma_\phi t, b)$, no cooling or heating. P6: best $n$ over $(\Gamma_\phi t, \Gamma_h t)$ for a
# hot bath $\Gamma_c = \Gamma_h$ at $b = 1$. Both maps use the paper engine settings. Dots: $n^*$ from
# `QuantumOptics.timeevolution.master` along three rows of P1 ($b \approx 0.3, 0.9, 2.2$) and two rows of P6
# ($\Gamma_h t \approx 0.003, 0.03$), every third column; white edge = same $n^*$ as the engine, red edge = different.
# (c) worst-$n$ relative difference of the minimum QCRB, master equation vs engine.

# %%
NV = 0:5
gps = 10 .^ range(-2, log10(500), length=36)
bs = 10 .^ range(-2, log10(3), length=20)
ghs = 10 .^ range(-3, log10(0.3), length=24)
ptsP1 = [(iy, ix, bs[iy], gps[ix], 0.0) for iy in eachindex(bs) for ix in eachindex(gps)]
ptsP6 = [(iy, ix, 1.0, gps[ix], ghs[iy]) for iy in eachindex(ghs) for ix in eachindex(gps)]
allpts = vcat([(:P1, p...) for p in ptsP1], [(:P6, p...) for p in ptsP6])
allpts = allpts[sortperm([-p[5] for p in allpts])]                     # strong dephasing first
t = @elapsed vP = tmap(allpts) do (mp, iy, ix, b, gp, gh)
    [engine_min(n, 0.0, b, gp, gh, gh)[1] for n in NV]
end
@printf("P1 + P6 maps: %d points × %d states in %.0f s\n", length(allpts), length(NV), t)
PRES = Dict((p[1], p[2], p[3]) => v for (p, v) in zip(allpts, vP))
write_csv("fig_P8_engine_maps.csv", ["map", "iy", "ix", "b", "Gphi_t", "Gc_t", "Gh_t", "q_n0", "q_n1", "q_n2", "q_n3", "q_n4", "q_n5"],
          sort([(String(p[1]), p[2], p[3], p[4], p[5], p[6], p[6], PRES[(p[1], p[2], p[3])]...) for p in allpts]))

# %%
function qo_minq(n, b, gp, gc, gh, a0; d, h=1e-4)
    fb = FockBasis(d - 1); a = destroy(fb); ad = create(fb)
    J = typeof(a)[]; rates = Float64[]
    gp > 0 && (push!(J, number(fb)); push!(rates, gp)); gc > 0 && (push!(J, a); push!(rates, gc)); gh > 0 && (push!(J, ad); push!(rates, gh))
    ρ0 = dm(Ket(fb, complex.(squeezed_fock_frame(n, 0.0, d))))
    ev(bb) = timeevolution.master([0.0, 1.0], ρ0, im * bb * (ad - a), J; rates=rates, reltol=1e-10, abstol=1e-12)[2][end].data
    ρp, ρm = ev(b + h), ev(b - h); ρ = (ρp .+ ρm) ./ 2; dρ = (ρp .- ρm) ./ (2h)
    _, q = golden(x -> qcrb_at(ρ, dρ, x; frame=:engine), max(0.02, a0 - 0.06), a0 + 0.06)
    return q
end
rowsel(vals, targets) = unique([argmin(abs.(log.(vals) .- log(t))) for t in targets])
valpts = vcat([(:P1, iy, ix) for iy in rowsel(bs, [0.3, 0.9, 2.2]) for ix in 1:3:length(gps)],
              [(:P6, iy, ix) for iy in rowsel(ghs, [0.003, 0.03]) for ix in 1:3:length(gps)])
valpts = valpts[sortperm([-gps[p[3]] for p in valpts])]
t = @elapsed vQO = tmap(valpts) do (mp, iy, ix)
    b, gh = mp == :P1 ? (bs[iy], 0.0) : (1.0, ghs[iy]); gp = gps[ix]
    map(NV) do n
        q, a0 = engine_min(n, 0.0, b, gp, gh, gh)
        ρe, _ = engine_state(n, 0.0, b, gp, gh, gh)
        qo_minq(n, b, gp, gh, gh, a0; d=size(ρe, 1) + 6)
    end
end
@printf("QuantumOptics validation: %d points × %d states in %.0f s\n", length(valpts), length(NV), t)
VRES = Dict(zip(valpts, vQO))
write_csv("fig_P8_master_points.csv", ["map", "iy", "ix", "b", "Gphi_t", "Gh_t", "qo_n0", "qo_n1", "qo_n2", "qo_n3", "qo_n4", "qo_n5"],
          sort([(String(p[1]), p[2], p[3], p[1] == :P1 ? bs[p[2]] : 1.0, gps[p[3]], p[1] == :P1 ? 0.0 : ghs[p[2]], VRES[p]...) for p in valpts]))
worst = maximum(maximum(abs.(VRES[p] ./ PRES[p] .- 1)) for p in valpts)
same = count(p -> argmin(VRES[p]) == argmin(PRES[p]), valpts)
@printf("same n* on %d / %d points; worst min-QCRB difference (any n) %.1e\n", same, length(valpts), worst)
for p in valpts
    argmin(VRES[p]) == argmin(PRES[p]) && continue
    s = sort(PRES[p]); @printf("  differs at %s Γφt = %.3g: engine n* = %d, master n* = %d; engine's top two differ by %.3f%%\n",
                               p[1], gps[p[3]], argmin(PRES[p]) - 1, argmin(VRES[p]) - 1, 100(s[2] / s[1] - 1))
end

# %%
function draw_P8()
    E = Dict(); for d in readcsv("fig_P8_engine_maps.csv"); E[(Symbol(d[1]), parse(Int, d[2]), parse(Int, d[3]))] = parse.(Float64, d[8:13]); end
    M = Dict(); for d in readcsv("fig_P8_master_points.csv"); M[(Symbol(d[1]), parse(Int, d[2]), parse(Int, d[3]))] = parse.(Float64, d[7:12]); end
    cmap = mcolors.ListedColormap(NCOL)
    fig = figure(figsize=(W2[1], 2.5))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.05, 0.3, 1.1], wspace=0.55, left=0.08, right=0.99, bottom=0.17, top=0.93)
    ax = [fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2]), fig.add_subplot(gs[1, 5])]; cax = fig.add_subplot(gs[1, 3])
    local mesh
    for (k, (mp, ys, ylab)) in enumerate([(:P1, bs, L"signal $b$"), (:P6, ghs, L"hot bath $\Gamma_h t_{sig}=\Gamma_c t_{sig}$")])
        ns = [Float64(argmin(E[(mp, iy, ix)]) - 1) for iy in eachindex(ys), ix in eachindex(gps)]
        mesh = ax[k].pcolormesh(gps, ys, ns, cmap=cmap, vmin=-0.5, vmax=5.5, shading="nearest", rasterized=true)
        for ((m2, iy, ix), q) in M
            m2 == mp || continue
            nm = argmin(q) - 1; ok = nm == argmin(E[(mp, iy, ix)]) - 1
            ax[k].scatter([gps[ix]], [ys[iy]], s=16, color=NCOL[nm+1], edgecolors=ok ? "black" : "red", linewidths=ok ? 0.6 : 1.6, zorder=5)
        end
        ax[k].set_xscale("log"); ax[k].set_yscale("log"); ax[k].grid(false)
        ax[k].set_xlabel(L"dephasing $\Gamma_\phi t_{sig}$"); ax[k].set_ylabel(ylab)
    end
    cb = fig.colorbar(mesh, cax=cax, ticks=0:5); cb.set_label(L"best Fock state $n^*$", fontsize=7.5)
    for (lab, mp, iys, mk) in (("P1", :P1, sort(unique([k[2] for k in keys(M) if k[1] == :P1])), "o"), ("P6", :P6, sort(unique([k[2] for k in keys(M) if k[1] == :P6])), "s"))
        for (j, iy) in enumerate(iys)
            ixs = sort([k[3] for k in keys(M) if k[1] == mp && k[2] == iy])
            ax[3].loglog(gps[ixs], [maximum(abs.(M[(mp, iy, ix)] ./ E[(mp, iy, ix)] .- 1)) for ix in ixs], mk * "-", ms=3,
                         color=COLORS[mp == :P1 ? j : 3 + j], lw=1.0,
                         label=mp == :P1 ? @sprintf("P1, \$b=%.2f\$", bs[iy]) : @sprintf("P6, \$\\Gamma_h t=%.3f\$", ghs[iy]))
        end
    end
    ax[3].set_xlabel(L"dephasing $\Gamma_\phi t_{sig}$"); ax[3].set_ylabel(L"$|\mathrm{QCRB}_{\rm master}/\mathrm{QCRB}_{\rm engine}-1|$")
    ax[3].legend(fontsize=5.8, loc="lower right")
    panel_labels!(ax; x=-0.28)
    save_fig(fig, "julia_P8_master_validation")
end
draw_P8()

# %% [markdown]
# Redraw everything from the CSV files only (no simulation):

# %%
draw_R1(); draw_P4(); draw_T4(); draw_P8()
