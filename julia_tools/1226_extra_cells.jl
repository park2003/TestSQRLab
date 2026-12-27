# %% [markdown]
# # 1226 Part 4 — Extra simulations the paper still needs
#
# 1. **Dead time with Fock states under cooling** — Eq. (12) was verified only for the vacuum. Here $x^*(d)$ and
#    $Y_\times(d)$ are computed for $n = 1, 3, 5$ from the exact Eq. (6) (exact for cooling at any signal) and compared
#    with the vacuum closed form.
# 2. **Best $n$ per protocol under dephasing + cooling** — the R2 map (optimal division of a fixed time) when every
#    protocol picks its best $n \le 5$: at $b \to 0$ (Eq. 14b, `qcrb_mixed`) and at finite total signal $M = 0.1, 0.3$ (engine).
# 3. **Squeezed states under dephasing** — the best $(n, r)$ for a given noise per round, from the exact weak-force series (Eq. 14c), plus engine spot checks at finite $b$.
# 4. **Strong dephasing** — $R(m)$ for all three rows of the old Table IV with the best $n$ in each protocol, from the engine and from Eq. (15).
#
# Raw results go to `data/1226/p4_*.csv`; figures go to `plots/1226/julia/new_*.pdf`.

# %%
include(joinpath(@__DIR__, "julia_tools", "nb_setup.jl"))
const NCOL = ["#2E5EAA", "#E9A03B", "#2A9D8F", "#D1495B", "#6C4BA6", "#8C6D5A"]
const mcolors = PyPlot.matplotlib.colors
clear_ro!() = (empty!(PaperLib.RO_FRAME); empty!(PaperLib.RO); GC.gc(true))

# %% [markdown]
# ## 4.1 Dead time with Fock states under cooling
#
# Model of Eq. (12): $m$ rounds of $t_{sig}$ signal plus $t_d$ dead time, $Y = \Gamma T_{tot}$, $x = \Gamma t_{sig}$, $d = \Gamma t_d$.
# With the exact single-round bound $q_n(x) = \min_a \mathrm{QCRB}_{th}(a; n, \Gamma t = x)$:
# $$\frac{\mathrm{Var}(M_{tot})}{Y\,\mathrm{QCRB}_0(n)} = \frac{(x+d)\,q_n(x)}{x^2\,\mathrm{QCRB}_0(n)}\quad(\text{continuous } m = Y/(x+d)),$$
# which for $n = 0$ reduces to $(x+d)/[4(1-e^{-x/2})^2]$ (Eq. 12). $x^*(d; n)$ is its global minimum over $x$,
# and $Y_\times(d; n)$ is the first budget at which two rounds beat one:
# $q_n(Y/2-d)/[2(Y/2-d)^2] < q_n(Y-d)/(Y-d)^2$.

# %%
qn(n, x) = min_qcrb_th(n, 0.0, x, 0.0)[1]
Fdead(n, x, d) = (x + d) * qn(n, x) / (x^2 * Q0(n))
function xstar_num(n, d)
    xs = collect(0.02:0.02:16.0)
    v = [Fdead(n, x, d) for x in xs]; k = argmin(v)
    x, fx = golden(x -> Fdead(n, x, d), xs[max(k - 1, 1)], xs[min(k + 1, end)]; it=80)
    return fx < v[k] ? (x, fx) : (xs[k], v[k])
end
D2dead(n, Y, d) = (x1 = Y - d; x2 = Y / 2 - d; qn(n, x2) / (2x2^2) / (qn(n, x1) / x1^2) - 1)     # < 0: two rounds better
function Yx_num(n, d)
    Ys = 2d .+ vcat(collect(range(1e-3, 1.0, length=400)), collect(range(1.0, 24.0, length=1200))[2:end])
    v = [D2dead(n, Y, d) for Y in Ys]
    idx = findall(i -> sign(v[i]) != sign(v[i+1]), 1:length(v)-1)
    roots = [brentq(Y -> D2dead(n, Y, d), Ys[i], Ys[i+1]) for i in idx]
    return roots       # all sign changes: first = Y_x; more than one = re-entrant windows
end
DS = collect(0.0:0.25:5.0)
jobs41 = [(n, d) for n in (0, 1, 3, 5) for d in DS]
t = @elapsed res41 = tmap(j -> (xstar_num(j...), Yx_num(j...)), jobs41)
R41 = Dict(zip(jobs41, res41))
@printf("%d (n, d) points in %.0f s\n", length(jobs41), t)
println(" check n = 0 numeric vs Eq. 12: max |x*_num − x*(d)| = ",
        @sprintf("%.1e", maximum(abs(R41[(0, d)][1][1] - ystar_dead(d)) for d in DS)),
        ", max |floor_num/floor − 1| = ", @sprintf("%.1e", maximum(abs(R41[(0, d)][1][2] / var_floor_dead(d) - 1) for d in DS)),
        ", max |Y_x,num − Y_x(d)| = ", @sprintf("%.1e", maximum(abs(R41[(0, d)][2][1] - Yx_dead(d)) for d in DS)))
@printf("\n%5s | %-27s | %-27s | %-27s | %-27s\n", "d", "n=0: x*, floor, Y_x", "n=1", "n=3", "n=5")
for d in DS[1:2:end]
    cells = [@sprintf("%5.3f %6.4f %6.3f%s", R41[(n, d)][1]..., R41[(n, d)][2][1], length(R41[(n, d)][2]) > 1 ? " (+$(length(R41[(n, d)][2]) - 1))" : "    ") for n in (0, 1, 3, 5)]
    @printf("%5.2f | %s\n", d, join(cells, " | "))
end
println("(+k): k more sign changes of Var(2)/Var(1) − 1 beyond Y_x, i.e. re-entrant windows")
println("\nabsolute floor Var_min/(Y) = floor × QCRB_0(n), smaller is better:")
for d in (0.0, 0.5, 1.0, 2.0, 5.0)
    @printf("  d = %.1f: %s\n", d, join([@sprintf("n=%d %.4f", n, R41[(n, d)][1][2] * Q0(n)) for n in (0, 1, 3, 5)], ",  "))
end
# engine spot checks: the round of length x* with dead time d = 1 (finite b = 0.3; cooling keeps Eq. 6 exact)
for n in (1, 3, 5)
    x = R41[(n, 1.0)][1][1]
    q, _ = engine_min(n, 0.0, 0.3, 0.0, x, 0.0)
    @printf("  engine at x*(d=1; n=%d) = %.4f, b = 0.3: QCRB %.6g vs Eq. 6 %.6g (rel %.1e)\n", n, x, q, qn(n, x), q / qn(n, x) - 1)
end
write_csv("p4_dead_time_fock.csv", ["n", "d", "x_star", "floor_over_Y_QCRB0n", "floor_over_Y_abs", "Y_x_first", "Y_sign_changes", "x_star_vacuum_closed", "Y_x_vacuum_closed"],
          [(n, d, R41[(n, d)][1][1], R41[(n, d)][1][2], R41[(n, d)][1][2] * Q0(n), R41[(n, d)][2][1], join(round.(R41[(n, d)][2], digits=5), ";"),
            ystar_dead(d), Yx_dead(d)) for (n, d) in jobs41])

# %%
let
    fig, ax = subplots(1, 2, figsize=W2)
    dd = range(0, 5, length=200)
    ax[1].plot(dd, ystar_dead.(dd), color="k", lw=1.6, label="vacuum, Eq. (12)")
    ax[2].plot(dd, Yx_dead.(dd), color="k", lw=1.6, label="vacuum, Eq. (12)")
    for (k, n) in enumerate((1, 3, 5))
        ax[1].plot(DS, [R41[(n, d)][1][1] for d in DS], "o-", color=NCOL[[2, 4, 6][k]], ms=3, lw=1.0, label="\$n=$n\$")
        ax[2].plot(DS[2:end], [R41[(n, d)][2][1] for d in DS[2:end]], "o-", color=NCOL[[2, 4, 6][k]], ms=3, lw=1.0, label="\$n=$n\$")
        ax[2].plot([0.0], [R41[(n, 0.0)][2][1]], "o", mfc="white", mec=NCOL[[2, 4, 6][k]], ms=4)
    end
    ax[1].set_xlabel(L"dead time $d=\Gamma t_d$"); ax[1].set_ylabel(L"optimal noise per round $x^*(d)$"); ax[1].legend(loc="lower right")
    ax[2].set_xlabel(L"dead time $d=\Gamma t_d$"); ax[2].set_ylabel(L"$Y_\times(d)=\Gamma T_{tot}$"); ax[2].legend(loc="upper left")
    ax[2].annotate("\$d=0\$: re-entrant window\n(first crossing shown)", (0.05, 0.3), xytext=(0.6, 1.2), fontsize=6.5, arrowprops=Dict("arrowstyle" => "->", "lw" => 0.6))
    panel_labels!(ax); fig.tight_layout(); save_fig(fig, "new_dead_time_fock")
end

# %% [markdown]
# ## 4.2 Best $n$ per protocol: optimal division of a fixed time (R2 map)
#
# $\mathrm{Var}(M; m) = \min_{n\le5} m\,q_n(\Gamma_\phi T/m, \Gamma_c T/m)$. At $b\to0$, $q_n$ is Eq. (14b), exact for Fock states
# under any noise mix. At finite total signal $M$ (per-round $b = M/m$), $q_n$ is the engine. No heating; the grid
# spans the 1125 R2 axes. Each protocol (every $m$, including one exposure) picks its own best $n$.

# %%
gpT = 10 .^ range(-1, 2, length=24); gcT = 10 .^ range(-2, 1, length=24)
mmax_of(Y) = ceil(Int, 3Y / Y_STAR) + 4
function best_division_small(GpT, GcT)
    vs = [(m, n, m * min_small(n, GpT / m, GcT / m, 0.0)) for m in 1:mmax_of(GpT + GcT) for n in 0:5]
    k = argmin(last.(vs)); one = minimum(v[3] for v in vs if v[1] == 1)
    return (m=vs[k][1], n=vs[k][2], var=vs[k][3], n1=argmin([v[3] for v in vs if v[1] == 1]) - 1, gain=one / vs[k][3],
            fock0=minimum(v[3] for v in vs if v[2] == 0))
end
pts = [(i, j) for i in eachindex(gcT) for j in eachindex(gpT)]
t = @elapsed B0 = tmap(p -> best_division_small(gpT[p[2]], gcT[p[1]]), pts)
B0d = Dict(zip(pts, B0))
@printf("b → 0 map: %d points in %.0f s; best n ≠ 0 at %d / %d points; vacuum within 1%% of the best everywhere: %s\n", length(pts), t,
        count(b -> b.n != 0, B0), length(pts), all(b -> b.fock0 / b.var - 1 < 0.01, B0))

# finite signal: coarser grid, m scanned up to 2 m_opt(b→0) + 4
gpF = 10 .^ range(-1, 2, length=14); gcF = 10 .^ range(-2, 1, length=14)
ptsF = [(i, j, M) for M in (0.1, 0.3) for i in eachindex(gcF) for j in eachindex(gpF)]
function best_division_engine(GpT, GcT, M)
    m0 = best_division_small(GpT, GcT).m
    vs = [(m, n, m * Q(n, M / m, GpT / m, GcT / m, 0.0)) for m in 1:min(mmax_of(GpT + GcT), 2m0 + 4) for n in 0:5]
    k = argmin(last.(vs)); one = minimum(v[3] for v in vs if v[1] == 1)
    return (m=vs[k][1], n=vs[k][2], var=vs[k][3], n1=argmin([v[3] for v in vs if v[1] == 1]) - 1, gain=one / vs[k][3], m0=m0)
end
ptsF = ptsF[sortperm([-gpF[p[2]] for p in ptsF])]
t = @elapsed BF = tmap(p -> best_division_engine(gpF[p[2]], gcF[p[1]], p[3]), ptsF)
BFd = Dict(zip(ptsF, BF))
@printf("finite-signal maps: %d points in %.0f s\n", length(ptsF), t)
for M in (0.1, 0.3)
    sel = [BFd[p] for p in ptsF if p[3] == M]
    @printf("  M = %.1f: best n ≠ 0 at %d / %d points (n* used: %s); m_opt differs from b→0 at %d points (max ratio %.2f)\n", M,
            count(b -> b.n != 0, sel), length(sel), join(sort(unique([b.n for b in sel])), ","), count(b -> b.m != b.m0, sel), maximum(b.m / b.m0 for b in sel))
end
write_csv("p4_best_n_division.csv", ["signal", "Gphi_T", "Gc_T", "m_opt", "n_at_m_opt", "n_one_exposure", "Var_M", "gain_vs_one_exposure", "m_opt_b_to_0"],
          vcat([("b->0", gpT[p[2]], gcT[p[1]], B0d[p].m, B0d[p].n, B0d[p].n1, B0d[p].var, B0d[p].gain, B0d[p].m) for p in pts],
               [("M=$(p[3])", gpF[p[2]], gcF[p[1]], BFd[p].m, BFd[p].n, BFd[p].n1, BFd[p].var, BFd[p].gain, BFd[p].m0) for p in sort(ptsF)]))

# %%
let
    fig, axs = subplots(2, 3, figsize=(W2[1], 4.5), sharex=true, sharey=true)
    cmapn = mcolors.ListedColormap(NCOL)
    local pm, pn
    for (c, (lab, X, Y, get)) in enumerate([(L"$b\to0$ (Eq. 14b)", gpT, gcT, (i, j) -> B0d[(i, j)]),
                                            (L"$M=0.1$ (engine)", gpF, gcF, (i, j) -> BFd[(i, j, 0.1)]),
                                            (L"$M=0.3$ (engine)", gpF, gcF, (i, j) -> BFd[(i, j, 0.3)])])
        Mm = [Float64(get(i, j).m) for i in eachindex(Y), j in eachindex(X)]
        Nn = [Float64(get(i, j).n) for i in eachindex(Y), j in eachindex(X)]
        pm = axs[1, c].pcolormesh(X, Y, Mm, cmap="viridis", norm=mcolors.LogNorm(vmin=1, vmax=60), shading="nearest", rasterized=true)
        axs[1, c].contour(X, Y, Mm, levels=[1.5, 2.5, 4.5, 9.5, 19.5], colors="white", linewidths=0.7)
        pn = axs[2, c].pcolormesh(X, Y, Nn, cmap=cmapn, vmin=-0.5, vmax=5.5, shading="nearest", rasterized=true)
        axs[1, c].text(0.04, 0.05, lab, transform=axs[1, c].transAxes, color="white", fontsize=7, va="bottom")
        for a in axs[:, c]; a.set_xscale("log"); a.set_yscale("log"); a.grid(false); end
        axs[2, c].set_xlabel(L"total dephasing $\Gamma_\phi T$")
    end
    for r in 1:2; axs[r, 1].set_ylabel(L"total cooling $\Gamma_c T$"); end
    c1 = fig.colorbar(pm, ax=axs[1, :], fraction=0.025, pad=0.02); c1.set_label(L"$m_{opt}$", fontsize=7.5)
    c2 = fig.colorbar(pn, ax=axs[2, :], ticks=0:5, fraction=0.025, pad=0.02); c2.set_label(L"best $n$ at $m_{opt}$", fontsize=7.5)
    panel_labels!(permutedims(axs)[:]; x=-0.12)
    save_fig(fig, "new_best_n_division_map")
end

# %% [markdown]
# ## 4.3 Squeezed states under dephasing: best $(n, r)$ per protocol
#
# Exact weak-force series (Eq. 14c) for $\hat S(r)|n\rangle$, $n \le 5$, $0 \le r \le 1.2$, as a function of the noise per round
# $x = \Gamma_\phi t$. Protocol B (one exposure) uses $x = \Gamma_\phi T$; protocol A ($m$ rounds) uses $x = \Gamma_\phi T/m$. Each picks the
# best state for its own $x$. The minimum over the readout is refined by golden section on a grid scaled by $e^r$.

# %%
RS = collect(0.0:0.1:1.2); NS = 0:5
XS = vcat(0.0, 10 .^ range(-2, log10(5), length=25))
function series_curve(n, r)
    d = choose_d(n, r, 0); while (v = squeezed_fock_frame(n, r, d); sum(abs2, v[end-3:end]) > 1e-10); d += 6; end
    rho0 = outer(squeezed_fock_frame(n, r, d))
    ag = collect(range(0.05, 2.6 * exp(r), length=70)); Vs = [displace_exact(2im * a, d) for a in ag]
    out = Float64[]
    for x in XS
        rT, dr = weak_series_state(rho0, x)
        q = [1 / qfi_from_C(PaperLib.trprod(V, rT), PaperLib.trprod(V, dr)) for V in Vs]; k = argmin(q)
        _, v = golden(a -> qcrb_at(rT, dr, a), ag[max(k - 1, 1)], ag[min(k + 1, end)]; it=40)
        push!(out, min(v, q[k]))
    end
    return out
end
jobs43 = [(n, r) for n in NS for r in RS]
jobs43 = jobs43[sortperm([-(r + 0.01n) for (n, r) in jobs43])]
t = @elapsed v43 = tmap(j -> series_curve(j...), jobs43)
S43 = Dict(zip(jobs43, v43))
@printf("%d states × %d noise values in %.0f s\n", length(jobs43), length(XS), t)
best_at(k; rs=RS, ns=NS) = (c = [(S43[(n, r)][k], n, r) for n in ns for r in rs]; minimum(c))
@printf("%8s | %-22s | %-22s | %-22s | %s\n", "x=Γφt", "best overall (n, r)", "best squeezed vacuum", "best Fock", "gain vs best Fock")
for (k, x) in enumerate(XS)
    b = best_at(k); sv = best_at(k; ns=0:0); fk = best_at(k; rs=[0.0])
    @printf("%8.4f | %8.4f (n=%d, r=%.1f) | %8.4f (r=%.1f)        | %8.4f (n=%d)         | %.3f\n", x, b[1], b[2], b[3], sv[1], sv[3], fk[1], fk[2], fk[1] / b[1])
end
write_csv("p4_squeezed_dephasing_series.csv", ["n", "r", "Gphi_t", "qcrb_series"], [(n, r, XS[k], S43[(n, r)][k]) for (n, r) in sort(jobs43) for k in eachindex(XS)])

# division with the best state per protocol: Var(m) = m q_best(Y/m), log-interpolated in x
logi(xs, ys, x) = (x <= xs[2] ? ys[2] : (k = searchsortedlast(xs, x); k >= length(xs) ? NaN :
                   exp(log(ys[k]) + (log(ys[k+1]) - log(ys[k])) * (log(x) - log(xs[k])) / (log(xs[k+1]) - log(xs[k])))))
qbest = [best_at(k)[1] for k in eachindex(XS)]; qfock = [best_at(k; rs=[0.0])[1] for k in eachindex(XS)]
println("\noptimal division of a fixed dephasing budget Y = Γφ T (b → 0):")
for Y in (0.5, 1.0, 2.0, 4.0)
    ms = [m for m in 1:40 if XS[2] <= Y / m <= XS[end]]
    vb = [m * logi(XS, qbest, Y / m) for m in ms]; vf = [m * logi(XS, qfock, Y / m) for m in ms]
    kb, kf = argmin(vb), argmin(vf)
    @printf("  Y = %.1f: best squeezed/Fock state per protocol m_opt = %d (Var/QCRB_0(0) = %.4f, one exposure %.4f) | Fock only m_opt = %d (%.4f) | leaky law m_opt = %d\n",
            Y, ms[kb], vb[kb] / Q0(0), logi(XS, qbest, Y) / Q0(0), ms[kf], vf[kf] / Q0(0), m_opt_budget(Y))
end

# %%
# engine spot checks at finite b for the best state at a few noise values
clear_ro!()
spots = []
for x in (0.1, 0.5, 1.0)
    k = findmin(abs.(XS .- x))[2]; b0 = best_at(k); n, r = b0[2], b0[3]
    for b in (1e-4, 0.1, 0.3)
        q, a = engine_min(n, r, b, XS[k], 0.0, 0.0; alphas=collect(range(0.05, 2.6exp(r), length=150)))
        push!(spots, (XS[k], n, r, b, q, b0[1], q / b0[1] - 1))
        @printf("  x = %.4f best (n=%d, r=%.1f): engine b = %-6g QCRB %.6g vs series (b→0) %.6g → %+.2e\n", XS[k], n, r, b, q, b0[1], q / b0[1] - 1)
    end
    clear_ro!()
end
write_csv("p4_squeezed_engine_spots.csv", ["Gphi_t", "n", "r", "b", "qcrb_engine", "qcrb_series_b0", "rel_diff"], spots)

# %%
let
    fig, ax = subplots(1, 2, figsize=W2)
    xs = XS[2:end]
    ax[1].loglog(xs, [best_at(k; rs=[0.0])[1] for k in 2:length(XS)], color=NCOL[2], label=L"best Fock ($r=0$)")
    ax[1].loglog(xs, [best_at(k; ns=0:0)[1] for k in 2:length(XS)], color=NCOL[3], label="best squeezed vacuum")
    ax[1].loglog(xs, [best_at(k)[1] for k in 2:length(XS)], color="k", lw=1.8, label=L"best $\hat S(r)|n\rangle$, $n\leq5$")
    ax[1].loglog(xs, Q0(0) ./ f.(xs) .^ 2, ":", color=NCOL[1], label=L"vacuum, $\mathrm{QCRB}_0/f^2$")
    sp = [s for s in spots if s[4] == 0.3]
    ax[1].plot(first.(sp), [s[5] for s in sp], "o", mfc="white", mec=COLORS[2], label=L"engine, best state, $b=0.3$")
    ax[1].set_xlabel(L"noise per round $\Gamma_\phi t$"); ax[1].set_ylabel(L"min QCRB ($b\to0$)"); ax[1].legend(fontsize=6.2, loc="upper left")
    ax[2].semilogx(xs, [best_at(k)[3] for k in 2:length(XS)], "o-", color=COLORS[1], ms=3, label=L"$r^*$")
    ax2 = ax[2].twinx()
    ax2.semilogx(xs, [best_at(k)[2] for k in 2:length(XS)], "s--", color=COLORS[2], ms=3, label=L"$n^*$")
    ax[2].set_xlabel(L"noise per round $\Gamma_\phi t$"); ax[2].set_ylabel(L"best squeezing $r^*$", color=COLORS[1])
    ax2.set_ylabel(L"best Fock number $n^*$", color=COLORS[2]); ax2.set_ylim(-0.3, 5.3); ax2.grid(false)
    ax2.spines["right"].set_visible(true)
    panel_labels!(ax); fig.tight_layout(); save_fig(fig, "new_squeezed_dephasing_best")
end

# %% [markdown]
# ## 4.4 Strong dephasing: $R(m)$ for the three rows of the old Table IV, best $n \le 5$ in each protocol
# $R(m) = \min_n \mathrm{QCRB}_A / \min_n \mathrm{QCRB}_B$ with $\mathrm{QCRB}_A = \mathrm{QCRB}(b, X)/m$ and $\mathrm{QCRB}_B = \mathrm{QCRB}(mb, mX)/m^2$.
# Engine: full Strang engine, $\alpha \le 4.5$. Eq. (15): $\max_{n,\alpha}$ of $\mathrm{QFI}_A$ and $\mathrm{QFI}_B$.

# %%
clear_ro!()
rows44 = [("X = 300, b = 0.3", 300.0, 0.3, [1, 2, 3, 5, 8, 12, 18]),
          ("X = 300, b = 1",   300.0, 1.0, [1, 2, 3, 4, 5, 6, 8, 12, 18]),
          ("X = 100, b = 1",   100.0, 1.0, [1, 2, 3, 4, 5])]
const AL45 = collect(0.05:0.01:4.49)
jobs44 = [(r, n, m) for r in eachindex(rows44) for n in 0:5 for m in rows44[r][4]]
jobs44 = jobs44[sortperm([-rows44[j[1]][2] * j[3] for j in jobs44])]
t = @elapsed v44 = tmap(j -> (row = rows44[j[1]]; engine_min(j[2], 0.0, j[3] * row[3], j[3] * row[2], 0.0, 0.0; alphas=AL45)), jobs44)
E44 = Dict(zip(jobs44, v44))
@printf("%d engine runs in %.0f s\n", length(jobs44), t)
afine = 0.05:0.002:4.498
out44 = []
for (r, (name, X, b, ms)) in enumerate(rows44)
    qA1 = [E44[(r, n, 1)][1] for n in 0:5]
    println("\n$name  (Γ_β = 4b²/X = $(round(4b^2 / X, digits=4)); X/(4b²·6) = $(round(X / (24b^2), digits=1)))")
    @printf("  %3s | %8s %6s %6s | %8s %6s %6s\n", "m", "R eng", "n*_A", "n*_B", "R Eq.15", "n*_A", "n*_B")
    for m in ms
        qB = [E44[(r, n, m)][1] for n in 0:5]
        Re = (minimum(qA1) / m) / (minimum(qB) / m^2)
        FA = [maximum(qfi_strong_AB(a, n, X, b, m)[1] for a in afine) for n in 0:5]
        FB = [maximum(qfi_strong_AB(a, n, X, b, m)[2] for a in afine) for n in 0:5]
        Rs = maximum(FB) / maximum(FA)
        push!(out44, (name, X, b, m, Re, argmin(qA1) - 1, argmin(qB) - 1, Rs, argmax(FA) - 1, argmax(FB) - 1, Rs / Re - 1))
        @printf("  %3d | %8.3f %6d %6d | %8.3f %6d %6d   (Eq. 15 / engine − 1 = %+.3f)\n", m, Re, argmin(qA1) - 1, argmin(qB) - 1, Rs, argmax(FA) - 1, argmax(FB) - 1, Rs / Re - 1)
    end
end
write_csv("p4_strong_dephasing_R.csv", ["row", "X", "b", "m", "R_engine", "nA_engine", "nB_engine", "R_eq15", "nA_eq15", "nB_eq15", "eq15_over_engine_minus_1"], out44)
write_csv("p4_strong_dephasing_engine_raw.csv", ["X", "b", "n", "m", "qcrb_engine", "alpha_opt"],
          [(rows44[r][2], rows44[r][3], n, m, E44[(r, n, m)]...) for (r, n, m) in sort(jobs44)])

# %%
let
    fig, ax = subplots(figsize=W1)
    for (r, (name, X, b, ms)) in enumerate(rows44)
        sel = [o for o in out44 if o[1] == name]
        ax.plot([o[4] for o in sel], [o[5] for o in sel], "o", color=COLORS[r], mfc="white", label="$name, engine")
        ax.plot([o[4] for o in sel], [o[8] for o in sel], "-", color=COLORS[r], lw=1.1)
    end
    ax.plot(1:18, 1:18, ":", color=COLORS[6], lw=0.9, label=L"$R=m$ (noiseless)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(L"rounds $m$"); ax.set_ylabel(L"$R(m)$, best $n\leq5$ per protocol")
    ax.legend(fontsize=6.3, loc="upper left", title="lines: Eq. (15)", title_fontsize=6.5)
    fig.tight_layout(); save_fig(fig, "new_strong_dephasing_R")
end
