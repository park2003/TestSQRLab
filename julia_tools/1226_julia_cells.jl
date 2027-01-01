# %% [markdown]
# # 1226 — Paper blueprint: equation-by-equation verification (Julia)
#
# Julia port of `1226_paper_blueprint_verification.ipynb`. It has the same sections, the same 225 checks and the same
# tolerances, in the same order, so the two notebooks can be compared line by line
# (`data/1226/julia_checks.csv`, compared in `results/1226_julia_summary.md`).
#
# **SIGNAL** → **SPLIT** → **MEASURE**
#
# 1. **SIGNAL.** Prepare $\hat S(r)|n\rangle$ and $|\uparrow\rangle$. Drive the force $\kappa$ for $t_{sig}$ while
#    cooling, heating and dephasing act (Eq. 10: Strang split, exact noise channel, $\partial_b\rho$ carried along).
# 2. **SPLIT.** Instantaneous SDF $\hat U = |+\rangle\langle+|\hat D(\alpha) + |-\rangle\langle-|\hat D(-\alpha)$.
# 3. **MEASURE.** Trace out the motion, keep the $2\times2$ spin state, compute its QFI (Eq. 3).
#
# **Code.** `src/PaperLib.jl` ports every closed form of `crosscheck_python/paper_lib.py`. The engine is not rewritten:
# `src/engine_1127.jl` is the 1113/1127 notebook engine copied verbatim (`NoiseStep`, `Drive`, `propagate`,
# `qcrb_from_state`, `displace_exact`, `q_engine`, `refine_min`, 1125 `m_cross_general`, `m_opt_general`).
# `PaperLib` adds only `propagate_general`: the same `NoiseStep` blocks applied to a complex operator, so that
# the blueprint frame ($\beta = ib$, readout $\hat D(2a)$) and the Lie ordering can be run literally.
# Engine settings: 30 Strang steps per unit $\Gamma t$, adaptive cutoff (tail population $< 10^{-10}$), exact Laguerre $\hat D(\xi)$.
#
# Dimensionless units: $t_{sig} = 1$, so `Gp, Gc, Gh` mean $\Gamma_\phi t_{sig}$, $\Gamma_c t_{sig}$, $\Gamma_h t_{sig}$, and $b = \kappa t_{sig}$.
#
# | Blueprint eq. | Julia (this notebook) | Python twin |
# |---|---|---|
# | 1, 9 | `NoiseStep` (1113), `PaperLib.liouvillian` | `engine.NoiseStep`, `paper_lib.liouvillian` |
# | 2, 3 | `sdf_spin_state`, `qcrb_curve`, `qfi_eigen`, `qfi_from_C` | same names |
# | 4–8 | `f`, `thermal_dictionary`, `qcrb_th`, `gamma_eff`, `readout_roots`, `min_qcrb_th`, `slope0`, `gamma_cross` | same names |
# | 10 | `propagate` + `Drive` (1127), `propagate_general`, `engine_min` | `paper_lib.propagate`, `engine_min` |
# | 11–13 | `R_leaky`, `m_cross`, `ystar_dead`, `Yx_dead`, `var_floor_dead`, `var_fock_cool`, `m_cross_fock_*` | same names |
# | 14–15 | `qcrb_weak`, `qcrb_mixed`, `weak_series_state`, `qfi_strong`, `qfi_strong_AB` | same names |
#
# Figures are drawn once at their printed size (single panel 3.4 in, two panels 6.9 in) without titles and
# saved as vector PDF to `plots/1226/julia/`; they replace `plots/1226/paper/*.pdf` once the Python/Julia comparison passes.

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 1]

# %% [markdown]
# ## 0. Setup

# %%
using Pkg; Pkg.activate(@__DIR__; io=devnull)
ENV["MPLBACKEND"] = "agg"
using LinearAlgebra, Printf, Random
using PyPlot
include(joinpath(@__DIR__, "src", "PaperLib.jl")); using .PaperLib
BLAS.set_num_threads(1)
const ROOT = @__DIR__
const PLOT_DIR = joinpath(ROOT, "plots", "1226", "julia"); mkpath(PLOT_DIR)
const DATA_DIR = joinpath(ROOT, "data", "1226"); mkpath(DATA_DIR)
commit = strip(read(Cmd(`git rev-parse --short HEAD`; dir=ROOT), String))
println("julia $(VERSION), $(Threads.nthreads()) threads, matplotlib $(PyPlot.matplotlib.__version__); repo at $commit")

const COLORS = ["#2E5EAA", "#D1495B", "#2A9D8F", "#E9A03B", "#6C4BA6", "#5C5C5C"]   # fixed categorical order (paper palette)
rcP = PyPlot.PyDict(PyPlot.matplotlib."rcParams")
for (k, v) in ("font.size" => 8, "axes.labelsize" => 8.5, "xtick.labelsize" => 7.5, "ytick.labelsize" => 7.5,
               "legend.fontsize" => 6.8, "lines.linewidth" => 1.3, "lines.markersize" => 4.5, "axes.grid" => true,
               "grid.alpha" => 0.25, "axes.spines.top" => false, "axes.spines.right" => false, "legend.frameon" => false,
               "pdf.fonttype" => 42, "savefig.pad_inches" => 0.02, "mathtext.fontset" => "stix", "font.family" => "STIXGeneral", "axes.linewidth" => 0.7)
    rcP[k] = v
end
const W1 = (3.4, 2.45)        # single panel: readable at 0.6 × linewidth
const W2 = (6.9, 2.5)         # two panels: readable at 0.95 × linewidth
isdefined(@__MODULE__, :NB_FIGS) || (NB_FIGS = String[])
function panel_labels!(axs; x=-0.17, y=1.0)
    for (k, ax) in enumerate(axs)
        ax.text(x, y, "($('a' + k - 1))", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
    end
end
function save_fig(fig, name)
    png = joinpath(PLOT_DIR, name * ".png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(joinpath(PLOT_DIR, name * ".pdf"), bbox_inches="tight", metadata=Dict("CreationDate" => nothing))
    push!(NB_FIGS, png)
    isdefined(Main, :IJulia) && display(fig)
    close(fig)
end

const CHECKS = NamedTuple[]
function check(eq, what, got, ref, tol; rel=true)
    err = rel ? abs(got / ref - 1) : abs(got - ref)
    ok = err <= tol
    push!(CHECKS, (eq=string(eq), what=what, got=Float64(got), ref=Float64(ref), err=Float64(err), tol=Float64(tol), rel=rel, ok=ok))
    @printf("  [%s] Eq. %s: %s: %s vs %s  (%s err %.1e, tol %.0e)\n", ok ? "ok" : "FAIL", eq, what,
            @sprintf("%.6g", got), @sprintf("%.6g", ref), rel ? "rel" : "abs", err, tol)
    return ok
end
outer(v) = v * v'
# threaded map. PyCall objects must not be finalised on a worker thread, so collect all garbage on the main thread
# first and keep plotting out of threaded regions.
function tmap(fn, xs)
    GC.gc(true)
    out = Vector{Any}(undef, length(xs))
    Threads.@threads :dynamic for i in eachindex(xs); out[i] = fn(xs[i]); end
    return [o for o in out]
end
linfit_slope(x, y) = (xm = sum(x) / length(x); ym = sum(y) / length(y); sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2))

# %% [markdown]
# ### 0.2 Is the code up to date?
#
# The Julia engine *is* the reference here, so this cell checks that `src/engine_1127.jl` reproduces the numbers the
# 1113/1127 notebooks saved: the 1113 engine at its own settings (51 levels, 6 steps per unit $\Gamma t$, padded
# exponential readout, minimum over a 0.01 grid), the 1127 $y_{opt}$/QCRB$_0$ table and the 1127 weak-force table
# (adaptive cutoff, 30 steps per unit $\Gamma t$, refined minimum). It also checks that `PaperLib.qcrb_th` (Eq. 6)
# equals the 1113 `qcrb_theory` term by term.

# %%
al = collect(0.05:0.01:2.59)
println("1113 engine (src/engine_1127.jl at 1113 settings) vs 1113 saved outputs (b = 2, Fock n):")
for (n, Gp, Gc, Gh, ref) in [(0, 0, 0, 0, 0.67957), (1, 0, 0, 0, 0.374884), (3, 0, 0, 0, 0.256426), (1, 0, 1.0, 0, 1.99675),
                             (1, 0, 0.5, 0.2, 2.39218), (1, 1.0, 0, 0, 1.34845), (1, 3.0, 0, 0, 5.42664), (1, 1.0, 0.3, 0.1, 3.98036)]
    ρ, dρ = propagate(squeezed_fock(n, 0.0, 51), Drive(2.0, Gp, Gc, Gh; d=51))
    q = minimum(qcrb_from_state(ρ, dρ, V) for V in readout_matrices(al, 51))
    check("0.2", "1113 engine n=$n (Γφ,Γc,Γh)=($Gp,$Gc,$Gh)", q, ref, 2e-5)
end
rng = MersenneTwister(1)
pts = [(0.1 + 1.9rand(rng), rand(rng, 0:5), 0.8rand(rng), 3rand(rng), rand(rng)) for _ in 1:200]
dmax = maximum(abs(qcrb_th(a, n, r, gc, gh) / qcrb_theory(a, n; r=r, Gc=gc, Gh=gh) - 1) for (a, n, r, gc, gh) in pts)
check("0.2", "PaperLib.qcrb_th == 1113 qcrb_theory (200 random points)", dmax, 0.0, 1e-13; rel=false)
for (n, y_ref, q_ref) in [(0, 1.000, 0.6796), (1, 3.732, 0.3748), (2, 7.056, 0.2960), (3, 10.573, 0.2564), (5, 17.863, 0.2135)]
    check("0.2", "1127: y_opt(n=$n) (table rounded to 3 dp)", y_opt0(n), y_ref, 5e-4; rel=false)
    check("0.2", "1127: QCRB_0(n=$n) (table rounded to 4 dp)", Q0(n), q_ref, 5e-5; rel=false)
end
for (n, g, ref) in [(0, 0.1, 0.71426), (0, 1.0, 1.09737), (1, 1.0, 0.60526), (3, 3.0, 0.95574)]
    check("0.2", "1127 weak table, engine n=$n Γφt=$g", engine_min(n, 0, 1e-4, g)[1], ref, 3e-5)
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 6]

# %%
let d = 18
    for (n, r, b, gp, gc, gh) in [(1, 0.3, 0.4, 0.5, 0.3, 0.1), (2, 0.0, 0.8, 1.0, 0.0, 0.0), (0, 0.5, 0.6, 0.2, 0.4, 0.4)]
        out = Dict{Symbol,Tuple{Float64,Float64}}()
        for fr in (:engine, :blueprint)
            rho0 = outer(squeezed_fock_frame(n, r, d; frame=fr))
            r1, d1 = propagate_general(rho0, b, gp, gc, gh; steps=800, frame=fr)
            r2, d2 = brute_propagate(rho0, b, gp, gc, gh; frame=fr)
            out[fr] = (qcrb_at(r1, d1, 0.8; frame=fr), qcrb_at(r2, d2, 0.8; frame=fr))
        end
        @printf("n=%d r=%g b=%g (Γφ,Γc,Γh)=(%g,%g,%g), a = 0.8:  engine frame %.8f | blueprint frame %.8f | brute Lindblad %.8f\n",
                n, r, b, gp, gc, gh, out[:engine][1], out[:blueprint][1], out[:blueprint][2])
        check("0.3", "blueprint frame = engine frame", out[:blueprint][1], out[:engine][1], 1e-10)
        check("0.3", "Strang engine = brute Lindblad", out[:blueprint][1], out[:blueprint][2], 1e-6)
    end
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 8]

# %%
let d = 16
    for (n, r, b, gp, gc, gh) in [(0, 0.0, 0.5, 0.3, 0.0, 0.0), (1, 0.4, 0.5, 0.0, 0.5, 0.1), (2, 0.2, 0.3, 0.6, 0.2, 0.2), (1, 0.0, 0.4, 0.1, 0.0, 0.3)]
        rho0 = outer(squeezed_fock_frame(n, r, d; frame=:blueprint))
        r1, d1 = propagate_general(rho0, b, gp, gc, gh; steps=1000, frame=:blueprint)
        r2, d2 = brute_propagate(rho0, b, gp, gc, gh; frame=:blueprint)
        e_r, e_d = maximum(abs.(r1 .- r2)), maximum(abs.(d1 .- d2))
        @printf("  n=%d r=%g b=%g (Γφ,Γc,Γh)=(%g,%g,%g): max|Δρ| = %.1e, max|Δ∂ρ| = %.1e\n", n, r, b, gp, gc, gh, e_r, e_d)
        check(1, "engine solves Eq. 1, case ($n, $r, $gp, $gc, $gh)", e_r, 0.0, 1e-6; rel=false)
    end
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 10]

# %%
let (n, r, b, gp, gc, gh, a) = (2, 0.3, 0.7, 0.8, 0.3, 0.1, 0.9)
    ρ, dρ = engine_state(n, r, b, gp, gc, gh; frame=:blueprint)
    S = sdf_spin_state(ρ, a; frame=:blueprint)
    C = tr(displace_exact(2a, size(ρ, 1)) * ρ)
    println("spin state after the split (|+>,|-> basis):"); display(round.(S, digits=6))
    check(2, "rho_spin[+,-] = C/2", abs(S[1, 2] - C / 2), 0.0, 1e-9; rel=false)
    check(2, "rho_spin[+,+] = 1/2", abs(S[1, 1] - 0.5), 0.0, 1e-9; rel=false)
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 12]

# %%
let
    fig, ax = subplots(1, 2, figsize=W2)
    for (idx, (lab, n, r, b, gp, gc, gh, a)) in enumerate([("dephasing, b = 0.8 (contrast ≠ 0)", 1, 0.0, 0.8, 2.0, 0, 0, 0.9),
                                                          ("cooling only, b = 0.8 (contrast = 0)", 1, 0.3, 0.8, 0, 0.5, 0.1, 0.9)])
        ρ, dρ = engine_state(n, r, b, gp, gc, gh; frame=:blueprint)
        S = sdf_spin_state(ρ, a; frame=:blueprint); dS = sdf_spin_state(dρ, a; frame=:blueprint)
        q_eig = qfi_eigen(S, dS)
        D = displace_exact(2a, size(ρ, 1)); C = tr(D * ρ); dC = tr(D * dρ)
        q_bloch = qfi_from_C(C, dC)
        V = abs(C); dV = real(conj(C) * dC) / V; dPhi = -imag(conj(C) * dC) / V^2
        phase, contrast = V^2 * dPhi^2, dV^2 / (1 - V^2)
        @printf("%s: QFI eigen %.8f | Bloch %.8f | phase %.6f + contrast %.2e = %.8f\n", lab, q_eig, q_bloch, phase, contrast, phase + contrast)
        check(3, "eigen = Bloch, $lab", q_eig, q_bloch, 1e-8)
        check(3, "Bloch = phase + contrast, $lab", phase + contrast, q_bloch, 1e-10)
        dr = [dV, V * dPhi]
        th = range(-π / 2, π / 2, length=4001)
        FI = @. (cos(th) * dr[1] + sin(th) * dr[2])^2 / (1 - (V * cos(th))^2)
        t_opt = abs(dV) > 1e-14 ? atan((1 - V^2) * V * dPhi / dV) : π / 2
        FIopt = (cos(t_opt) * dr[1] + sin(t_opt) * dr[2])^2 / (1 - (V * cos(t_opt))^2)
        check(3, "FI at θ_opt = QFI (attainable), $lab", FIopt, q_bloch, 1e-10)
        ax[idx].plot(rad2deg.(th), FI, color=COLORS[1], label=L"classical FI of $\sigma_\theta$")
        ax[idx].axhline(q_bloch, color=COLORS[2], ls="--", lw=1.1, label="QFI, Eq. (3)")
        ax[idx].axvline(rad2deg(t_opt), color=COLORS[6], ls=":", lw=1.1, label=L"$\theta_{opt}$")
        ax[idx].set_xlabel(L"$\theta$ from the Bloch vector (deg)")
        ax[idx].text(0.5, 0.86, idx == 1 ? L"dephasing, $b=0.8$ (contrast $\neq 0$)" : L"cooling only, $b=0.8$ (contrast $=0$)", transform=ax[idx].transAxes, va="top", ha="center", fontsize=7.5)
    end
    ax[1].set_ylabel("Fisher information"); ax[1].legend(loc="center right")
    panel_labels!(ax); fig.tight_layout()
    save_fig(fig, "eq03_attainability")
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 14]

# %%
let
    fig, ax = subplots(figsize=W1)
    gps = [0.0, 0.3, 1.0, 2.0, 4.0, 8.0]
    for (k, (n, r, b, gc, gh)) in enumerate([(2, 0.4, 0.8, 0.3, 0.1), (0, 0.0, 0.5, 0.0, 0.0), (1, 0.2, 0.6, 1.0, 0.2)])
        vals = Float64[]
        for gp in gps
            ρ, _ = engine_state(n, r, b, gp, gc, gh; frame=:blueprint)
            am = tr(ladder(size(ρ, 1)) * ρ)
            push!(vals, imag(am)); check(4, @sprintf("<a> n=%d r=%g Γ_L t=%.2f", n, r, gp + gc - gh), imag(am), b * f(gp + gc - gh), 3e-5)
        end
        yy = range(0, 9, length=200)
        ax.plot(yy .+ (gc - gh), b .* f.(yy .+ (gc - gh)), color=COLORS[k], lw=1.2)
        ax.plot(gps .+ (gc - gh), vals, "o", mfc="white", mec=COLORS[k], label="n=$n, r=$r, b=$b")
    end
    ρ, _ = engine_state(1, 0.0, 0.5, 0.05, 0.0, 0.4; frame=:blueprint)
    am = imag(tr(ladder(size(ρ, 1)) * ρ))
    check(4, "<a> net heating, Γ_L t = −0.35 (f > 1)", am, 0.5 * f(-0.35), 3e-5)
    ax.set_xlabel(L"$\Gamma_L t_{sig}$"); ax.set_ylabel(L"Im$\langle a\rangle$ $= b\,f(\Gamma_L t)$")
    ax.legend(title="lines: Eq. (4); markers: engine", title_fontsize=6.8)
    fig.tight_layout(); save_fig(fig, "eq04_drift_law")
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 16]

# %%
let
    fig, ax = subplots(figsize=W1)
    n, r = 1, 0.3
    etas = range(0, 2.4, length=25)
    for (k, (lab, gc, gh)) in enumerate([("cooling", 0.6, 0.0), ("cooling + heating", 0.6, 0.2), ("heating only (Γ<0)", 0.0, 0.3), ("hot bath Γc = Γh", 0.3, 0.3)])
        ρ, _ = engine_state(n, r, 0.0, 0.0, gc, gh; frame=:blueprint, d=60)
        chi0(e) = exp(-abs2(e * exp(-r)) / 2) * lag(n, abs2(e * exp(-r)))
        eng_chi = [real(tr(ρ * displace_exact(e, size(ρ, 1)))) for e in etas]
        th = [chi_thermal(e, chi0, gc, gh) for e in etas]
        check(5, "χ_th, $lab", maximum(abs.(eng_chi .- th)), 0.0, 1e-9; rel=false)
        ee = range(0, 2.4, length=300)
        ax.plot(ee, [chi_thermal(e, chi0, gc, gh) for e in ee], color=COLORS[k], lw=1.2)
        ax.plot(etas, eng_chi, "o", mfc="white", mec=COLORS[k], label=replace(lab, "Γ" => "\$\\Gamma\$"))
    end
    ax.set_xlabel(L"$\eta$ (real)"); ax.set_ylabel(L"$\chi(\eta)$"); ax.legend()
    fig.tight_layout(); save_fig(fig, "eq05_characteristic")
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 18]

# %%
let
    fig, ax = subplots(figsize=W1)
    aa = collect(0.15:0.01:2.59)
    for (k, (n, r, b, gc, gh)) in enumerate([(0, 0.0, 1.0, 0.0, 0.0), (1, 0.3, 0.5, 0.4, 0.1), (2, 0.0, 1.0, 0.0, 0.3), (3, 0.5, 0.7, 0.2, 0.2)])
        ρ, dρ = engine_state(n, r, b, 0.0, gc, gh)
        qe = qcrb_curve(ρ, dρ, aa)
        th = [qcrb_th(a, n, r, gc, gh) for a in aa]
        good = th .< 50
        check(6, "engine/Eq.6 over the a curve, n=$n r=$r b=$b Γc=$gc Γh=$gh", maximum(abs.(qe[good] ./ th[good] .- 1)), 0.0, 1e-4; rel=false)
        check(6, "engine min = Eq.6 min, n=$n r=$r b=$b Γc=$gc Γh=$gh", engine_min(n, r, b, 0, gc, gh)[1], min_qcrb_th(n, r, gc, gh)[1], 5e-6)
        ax.semilogy(aa, th, color=COLORS[k], lw=1.2, label="$n, $r, $b, ($gc, $gh)")
        ax.semilogy(aa[1:12:end], qe[1:12:end], "o", ms=3.5, mfc="white", mec=COLORS[k])
    end
    ax.set_ylim(0.4, 50); ax.set_xlabel(L"readout $a$"); ax.set_ylabel("QCRB")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5, columnspacing=1.0, handlelength=1.6,
              title=L"$n,\ r,\ b,\ (\Gamma_c t, \Gamma_h t)$   (lines: Eq. (6); markers: engine)", title_fontsize=6.5)
    fig.tight_layout(); save_fig(fig, "eq06_thermal_qcrb")
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 20]

# %%
let
    n, r = 3, 0.0
    gts = range(0.0, 2.0, length=101)   # extended past the last node hop (Γct ≈ 0.88)
    fig, ax = subplots(1, 2, figsize=W2)
    roots_a = [[a_from_y(y, r, g, 0) for y in readout_roots(n, gamma_eff(r, g, 0))] for g in gts]
    for lobe in 1:n+1
        ax[1].plot(gts, [length(ra) >= lobe ? ra[lobe] : NaN for ra in roots_a], color=COLORS[6], lw=0.8, alpha=0.6)
    end
    a_cf = [min_qcrb_th(n, r, g, 0)[2] for g in gts]
    ax[1].plot(gts, a_cf, color=COLORS[1], lw=1.8, label="global optimum, Eq. (7)")
    a_eng = Float64[]
    for g in gts[1:6:end]
        q, a = engine_min(n, r, 0.5, 0.0, g, 0.0); push!(a_eng, a)
        q_cf = min_qcrb_th(n, r, g, 0)[1]
        check(7, @sprintf("engine min QCRB = Eq.7 root value, n=3, Γct=%.2f", g), q, q_cf, 5e-5)   # 5e-5 = Strang budget used elsewhere; needed for Γct up to 2
    end
    ax[1].plot(gts[1:6:end], a_eng, "o", mfc="white", mec=COLORS[2], label=L"engine argmin, $b=0.5$")
    ax[1].axhline(0.5, color="k", ls=":", lw=0.9, label=L"$\Gamma t\to\infty$: $a_{opt}\to 1/(2\sqrt{2\bar n+1})$")
    ax[1].set_xlabel(L"$\Gamma_c t_{sig}$"); ax[1].set_ylabel(L"$a_{opt}$"); ax[1].legend(loc="upper right")
    gts2 = 10 .^ range(-1, 1.7, length=40)
    for (k, (n, nbar)) in enumerate([(0, 0.0), (3, 0.0), (0, 0.5), (3, 0.5)])
        ratio = [min_qcrb_th(n, 0, G * (nbar + 1), G * nbar)[1] / G^2 for G in gts2]
        ax[2].loglog(gts2, ratio, color=COLORS[k], label=latexstring("n=$n,\\ \\bar n=$nbar"))
        ax[2].axhline(ℯ * (2nbar + 1) / 16, color=COLORS[k], ls=":", lw=0.9)
        check(7, "floor at Γt=50, n=$n, n̄=$nbar", ratio[end], ℯ * (2nbar + 1) / 16, 2e-3)
    end
    G = 10.0; q, _ = engine_min(2, 0.0, 0.5, 0.0, G * 1.5, G * 0.5)
    check(7, "engine at Γt = 10, n = 2, n̄ = 0.5 vs Eq. 6 optimum (Strang residual 2.3e-5)", q, min_qcrb_th(2, 0, G * 1.5, G * 0.5)[1], 5e-5)
    ax[2].set_xlabel(L"$\Gamma t_{sig}$  ($\Gamma=\Gamma_c-\Gamma_h$)"); ax[2].set_ylabel(L"min QCRB$/(\Gamma t)^2$")
    ax[2].legend(loc="lower right", title=L"dotted: $e(2\bar n+1)/16$", title_fontsize=6.8)
    panel_labels!(ax); fig.tight_layout(); save_fig(fig, "eq07_readout_and_floor")
    for gt in (1.0, 5.0, 20.0)
        check(7, "hot bath (Γ→0), vacuum: min QCRB = e(1+2γt)/4 at γt=$gt", min_qcrb_th(0, 0, gt, gt)[1], ℯ * (1 + 2gt) / 4, 1e-6)
    end
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 22]

# %%
println(" n    r   n̄  | numerical  Eq.8     draft eq.115")
for (n, r, nbar) in [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (1, 0.2, 0), (1, 0, 0.5), (2, 0.1, 1.0)]
    h = 1e-5
    q(e) = min_qcrb_th(n, r, e * (nbar + 1), e * nbar)[1]
    num = (log(q(h)) - log(q(0.0))) / h
    @printf(" %d  %4.1f %4.1f | %8.4f  %8.4f  %8.4f\n", n, r, nbar, num, slope0(n, r, nbar), slope_draft_eq115(n, r, nbar))
    check(8, "slope n=$n r=$r n̄=$nbar", num, slope0(n, r, nbar), 2e-3)
end
function first_cross(nA, nB; gmax=0.6)
    dq(g) = min_qcrb_th(nA, 0, g, 0)[1] - min_qcrb_th(nB, 0, g, 0)[1]
    gg = range(1e-4, gmax, length=1200); v = dq.(gg); i = findfirst(i -> sign(v[i]) != sign(v[i+1]), 1:length(v)-1)
    return brentq(dq, gg[i], gg[i+1])
end
let
    fig, ax = subplots(figsize=W1)
    gts = range(0, 0.35, length=300)
    for n in 0:3
        ax.semilogy(gts, [min_qcrb_th(n, 0, g, 0)[1] for g in gts], color=COLORS[n+1], label="n = $n")
    end
    for (nA, nB) in [(1, 0), (2, 1), (3, 2)]
        g1 = gamma_cross(nA, nB); gx = first_cross(nA, nB)
        @printf("  n=%d vs n=%d: first-order Γt = %.4f, exact first intersection %.4f (ratio %.2f)\n", nA, nB, g1, gx, g1 / gx)
        ax.axvline(g1, color=COLORS[nA+1], ls=":", lw=1); ax.axvline(gx, color=COLORS[nA+1], ls="-", lw=0.6, alpha=0.5)
        check(8, "first-order crossover n=$nA/$nB vs exact first intersection (estimate, 5% tol)", g1, gx, 0.05)
    end
    ax.set_xlabel(L"$\Gamma_c t_{sig}$"); ax.set_ylabel("min QCRB")
    ax.legend(title="dotted: Eq. (8) crossover", title_fontsize=6.8)
    fig.tight_layout(); save_fig(fig, "eq08_slope_crossover")
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 24]

# %%
let d = 20
    rng = MersenneTwister(7)
    X = randn(rng, d, d) .+ im .* randn(rng, d, d); rho0 = X * X'; rho0 ./= tr(rho0)
    buf = zeros(ComplexF64, d)
    for (gp, gc, gh) in [(0.7, 0, 0), (0, 0.9, 0.3), (0.4, 0.5, 0.5), (1.2, 0.1, 0.6)]
        blk = apply_noise_any!(copy(rho0), NoiseStep(gp, gc, gh, 1.0, d), buf)
        dense = reshape(exp(liouvillian(d, 0.0, gp, gc, gh)) * vec(rho0), d, d)
        check(9, "blocks = dense exp, (Γφ,Γc,Γh)=($gp,$gc,$gh)", maximum(abs.(blk .- dense)), 0.0, 1e-12; rel=false)
        check(9, "trace conserved with cutoff clamp, ($gp, $gc, $gh)", abs(tr(blk) - 1), 0.0, 1e-12; rel=false)
        check(9, "positivity, min eigenvalue ($gp, $gc, $gh)", min(0, minimum(eigvals(Hermitian((blk + blk') / 2)))), 0.0, 1e-13; rel=false)
    end
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 26]

# %%
let d = 16, (n, r, b, gp, gc, gh) = (1, 0.3, 0.6, 0.8, 0.4, 0.1)
    rho0 = outer(squeezed_fock_frame(n, r, d; frame=:blueprint))
    rb, db = brute_propagate(rho0, b, gp, gc, gh; frame=:blueprint)
    Ns = [8, 16, 32, 64, 128, 256, 512]
    err = Dict(:strang => Float64[], :lie => Float64[]); derr = Float64[]
    for N in Ns, s in (:strang, :lie)
        rN, dN = propagate_general(rho0, b, gp, gc, gh; steps=N, frame=:blueprint, scheme=s)
        push!(err[s], maximum(abs.(rN .- rb)))
        s == :strang && push!(derr, maximum(abs.(dN .- db)))
    end
    p_strang = linfit_slope(log.(Ns[3:end]), log.(err[:strang][3:end]))
    p_lie = linfit_slope(log.(Ns[3:end]), log.(err[:lie][3:end]))
    check(10, "Strang global order (slope of log err vs log N)", p_strang, -2.0, 0.05; rel=false)
    check(10, "Lie global order", p_lie, -1.0, 0.05; rel=false)
    h = 1e-5
    rp, _ = propagate_general(rho0, b + h, gp, gc, gh; steps=256, frame=:blueprint)
    rm, _ = propagate_general(rho0, b - h, gp, gc, gh; steps=256, frame=:blueprint)
    _, d256 = propagate_general(rho0, b, gp, gc, gh; steps=256, frame=:blueprint)
    check(10, "propagated ∂ρ = finite difference of the same pipeline", maximum(abs.(d256 .- (rp .- rm) ./ (2h))), 0.0, 1e-8; rel=false)
    fig, ax = subplots(figsize=W1)
    ax.loglog(Ns, err[:strang], "o-", color=COLORS[1], label=@sprintf("Strang \$\\rho\$ (slope %.2f)", p_strang))
    ax.loglog(Ns, derr, "s--", color=COLORS[3], label=L"Strang $\partial_b\rho$")
    ax.loglog(Ns, err[:lie], "o-", color=COLORS[2], label=@sprintf("Lie \$\\rho\$ (slope %.2f)", p_lie))
    ax.set_xlabel(L"steps $N$"); ax.set_ylabel("max |error| vs exact Lindblad"); ax.legend()
    fig.tight_layout(); save_fig(fig, "eq10_strang_convergence")
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 28]

# %%
let
    ρ, dρ = engine_state(3, 0.0, 0.1, 2.5, 0, 0)
    a = 1.63
    S = sdf_spin_state(ρ, a; frame=:engine); dS = sdf_spin_state(dρ, a; frame=:engine)
    q1 = qfi_eigen(S, dS)
    for m in 1:5
        Rm, dRm = S, dS
        for _ in 1:m-1
            Rm, dRm = kron(Rm, S), kron(dRm, S) + kron(Rm, dS)
        end
        qm = qfi_eigen(Rm, dRm)
        @printf("  m = %d: QFI(ρ^⊗m) = %.6f,  m·QFI_1 = %.6f\n", m, qm, m * q1)
        check(11, "additivity m=$m", qm, m * q1, 1e-10)
    end
    @printf("  draft value at a = 1.63: QFI_5 = 6.365599 = 5 × 1.273120 → here 5 × %.6f = %.6f\n", q1, 5q1)
    check(11, "draft F_1 = 1.273120 at a = 1.63", q1, 1.273120, 2e-5)
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 30]

# %%
let
    YT = [0.1, 0.5, 1.0, 2.0, 4.0]
    cases = [("vacuum, pure cooling", 0, 0.0, 0.3, Y -> (0, Y, 0), true),
             ("Fock n=3, weak dephasing", 3, 0.0, 1e-4, Y -> (Y, 0, 0), true),
             ("vacuum, cooling + weak-force dephasing (Γ_L)", 0, 0.0, 1e-4, Y -> (0.6Y, 0.4Y, 0.0), true),
             ("Fock n=1, cooling", 1, 0.0, 0.3, Y -> (0, Y, 0), false),
             ("squeezed vacuum r=0.5, cooling", 0, 0.5, 0.3, Y -> (0, Y, 0), false),
             ("vacuum, n̄=0.5 (Γc=1.5Γ, Γh=0.5Γ)", 0, 0.0, 0.3, Y -> (0, 1.5Y, 0.5Y), false)]
    fig, ax = subplots(figsize=W1)
    for (k, (lab, n, r, b, rates, holds)) in enumerate(cases)
        ratios = Float64[]
        for Y in YT
            gp, gc, gh = rates(Y); GL = gp + gc - gh
            q, _ = engine_min(n, r, b, gp, gc, gh)
            push!(ratios, q / (Q0(n, r) / f(GL)^2))
        end
        worst = maximum(abs.(ratios .- 1))
        @printf("  %-38s: engine / [QCRB_0/f(Γ_L T)²] = %s\n", lab, join([@sprintf("%.4f", x) for x in ratios], ", "))
        if holds
            check(11, "T²f²/QCRB_0 holds: $lab", worst, 0.0, 1e-4; rel=false)
        else
            check(11, "T²f²/QCRB_0 FAILS as expected: $lab (deviation > 5%)", Float64(worst > 0.05), 1.0, 0; rel=false)
        end
        short = ["vacuum, cooling", "Fock 3, weak deph.", L"vacuum, cool. + deph. ($\Gamma_L$)", "Fock 1, cooling", L"sq. vacuum $r=0.5$, cooling", L"vacuum, $\bar n=0.5$"][k]
        YG = range(0.01, 4.0, length=400)   # continuous Eq. (6) curve resolves the Fock-1 lobe-hop cusp at Γ_L T ≈ 0.50
        cf = holds ? ones(length(YG)) : [(rr = rates(Y); min_qcrb_th(n, r, rr[2], rr[3])[1] / (Q0(n, r) / f(sum(rr .* (1, 1, -1)))^2)) for Y in YG]
        ax.plot(YG, cf, holds ? "-" : "--", color=COLORS[k], lw=holds ? 2.4 - 0.6k : 1.3, label=short)
        ax.plot(YT, ratios, "o", color=COLORS[k], ms=3.5, mfc="white", mec=COLORS[k])
    end
    ax.annotate(L"lobe hop, $a_{opt}$: 1.03$\to$0.31", xy=(0.499, 4.337), xytext=(1.15, 4.15), fontsize=6.3, arrowprops=Dict("arrowstyle"=>"->", "lw"=>0.6, "color"=>"0.3"))
    ax.axhline(1, color="k", lw=0.7); ax.set_xlabel(L"total noise $\Gamma_L T$"); ax.set_ylabel(L"engine $/\,[\mathrm{QCRB}_0/f^2]$")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.3, columnspacing=1.0, handlelength=1.8,
              title="solid: Eq. (11) holds;  dashed: envelope depends on T (Eq. (6));  markers: engine", title_fontsize=6.3)
    fig.tight_layout(); save_fig(fig, "eq11_condition")
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 32]

# %%
let
    fig, ax = subplots(figsize=W1)
    for (k, x) in enumerate([0.05, 0.2, 0.6])
        ms = unique(round.(Int, 10 .^ range(0, log10(max(3, 4m_cross(x))), length=300)))
        ax.loglog(ms, [R_leaky(m, x) for m in ms], color=COLORS[k], label=latexstring("x=\\Gamma t=$x"))
        for m in [2, max(2, round(Int, Y_STAR / x)), m_cross(x)]
            qA, _ = engine_min(0, 0, 0.3, 0, x, 0); qB, _ = engine_min(0, 0, 0.5, 0, m * x, 0)
            Re = m * qA / qB
            ax.plot(m, Re, "o", mfc="white", mec=COLORS[k])
            check("11b", "engine R(m=$m) at x=$x (Strang residual 2.3e-5)", Re, R_leaky(m, x), 5e-5)
        end
        @printf("  x=%g: R_max eq %.3f at m* = %.1f; m_x = %d\n", x, 4Y_STAR / (1 + Y_STAR)^2 / (x * f(x)^2), Y_STAR / x, m_cross(x))
    end
    ax.axhline(1, color="k", lw=0.7); ax.set_xlabel(L"$m$"); ax.set_ylabel(L"$R(m)$  ($>1$: accumulated better)")
    ax.legend(title="lines: Eq. (11b); markers: engine", title_fontsize=6.8)
    fig.tight_layout(); save_fig(fig, "eq11b_R_of_m")
end
check("11b", "m_x(0.2) = 111 (draft)", m_cross(0.2), 111, 0)
check("11b", "m_x(0.05) = 1641 (draft)", m_cross(0.05), 1641, 0)

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 34]

# %%
let
    ds = range(0, 5, length=26)
    ys, fl, yx, ysb, flb, yxb = (Float64[] for _ in 1:6)
    for d_ in ds
        g(x) = (x + d_) / (-expm1(-x / 2))^2
        xb, _ = golden(g, 1e-6, 60.0; it=200)
        Yb = brentq(Y -> var_dead(1, Y, d_) - var_dead(2, Y, d_), 2d_ + 1e-6, 300.0)
        push!(ys, ystar_dead(d_)); push!(fl, var_floor_dead(d_)); push!(yx, Yx_dead(d_))
        push!(ysb, xb); push!(flb, g(xb) / 4); push!(yxb, Yb)
    end
    check(12, "y*(d) closed = brute, max over d ∈ [0,5]", maximum(abs.(ys .- ysb)), 0.0, 1e-6; rel=false)
    check(12, "Var floor closed = brute", maximum(abs.(fl ./ flb .- 1)), 0.0, 1e-9; rel=false)
    check(12, "Y_x(d) closed = brute", maximum(abs.(yx .- yxb)), 0.0, 1e-8; rel=false)
    check(12, "d = 0: y* = 2.5129", ystar_dead(0), 2.512862, 1e-6)
    check(12, "d = 0: floor = 1.2277", var_floor_dead(0), 1.227704, 1e-6)
    check(12, "d = 0: Y_x = 4 ln(1+√2)", Yx_dead(0), 4log(1 + sqrt(2)), 1e-12)
    d_, Y = 1.0, 12.0
    vals = Dict{Int,Float64}()
    for m in 1:4
        x = Y / m - d_
        q, _ = engine_min(0, 0, 0.5, 0, x, 0)
        vals[m] = Y^2 * q / (m * x^2 * Q0(0))
        check(12, "engine Var(M_tot; m=$m) with dead time d=1, Y=12 (Strang residual 2.3e-5)", vals[m], var_dead(m, Y, d_), 5e-5)
    end
    println("  engine Var/QCRB_0 by m: ", Dict(m => round(v, digits=4) for (m, v) in vals),
            @sprintf("; continuous optimum %.4f at %.2f rounds", Y * var_floor_dead(d_), Y / (ystar_dead(d_) + d_)))
    fig, ax = subplots(1, 2, figsize=W2)
    ax[1].plot(ds, ys, color=COLORS[1], label=L"$x^*(d)$, Eq. (12)"); ax[1].plot(ds[1:3:end], ysb[1:3:end], "o", mfc="white", mec=COLORS[1], label="brute force")
    ax[1].plot(ds, fl, color=COLORS[2], label=L"$\mathrm{Var}_{min}/(Y\,\mathrm{QCRB}_0)$"); ax[1].plot(ds[1:3:end], flb[1:3:end], "o", mfc="white", mec=COLORS[2])
    ax[1].set_xlabel(L"dead time $d=\Gamma t_d$"); ax[1].legend()
    ax[2].plot(ds, yx, color=COLORS[3], label=L"$Y_\times(d)$, Eq. (12)"); ax[2].plot(ds[1:3:end], yxb[1:3:end], "o", mfc="white", mec=COLORS[3], label="brute force")
    ax[2].plot(ds, 2 .* ds .+ 4log(2 + sqrt(2)), ":", color=COLORS[6], lw=1, label=L"$2d+4\ln(2+\sqrt{2})$")
    ax[2].set_xlabel(L"dead time $d=\Gamma t_d$"); ax[2].set_ylabel(L"$\Gamma T_{tot}$"); ax[2].legend()
    panel_labels!(ax); fig.tight_layout(); save_fig(fig, "eq12_dead_time")
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 36]

# %%
D2(n, Y) = var_fock_cool(2, n, Y) / var_fock_cool(1, n, Y) - 1      # < 0: two rounds better
for (n, refs) in [(0, [3.5255]), (1, [0.396, 0.599, 4.745]), (3, [0.131, 0.153, 5.83]), (5, [0.077, 0.133, 6.46])]
    Ys = vcat(collect(range(0.01, 0.8, length=800)), collect(range(0.8, 8, length=720)))
    v = tmap(Y -> D2(n, Y), Ys)
    idx = findall(i -> sign(v[i]) != sign(v[i+1]), 1:length(v)-1)
    bnds = [brentq(Y -> D2(n, Y), Ys[i], Ys[i+1]) for i in idx]
    println("  n = $n: sign changes at ΓT = ", join([@sprintf("%.4f", x) for x in bnds], ", "), "   (draft Table II $refs)")
    for (bb, rr) in zip(bnds, refs); check(13, "Table II boundary n=$n (draft rounded)", bb, rr, 5e-4; rel=false); end
    if n >= 1
        check(13, "slope estimate 2ln2/λ vs exact first boundary, n=$n (estimate, 12% tol)", Yx_fock_slope(n), bnds[1], 0.12)
        Ymid = 0.5 * (bnds[2] + bnds[3])
        qe1, _ = engine_min(n, 0, 0.3, 0, Ymid, 0); qe2, _ = engine_min(n, 0, 0.15, 0, Ymid / 2, 0)
        check(13, @sprintf("engine D2 inside the 'one exposure again' window n=%d, ΓT=%.2f", n, Ymid), 2qe2 / qe1 - 1, D2(n, Ymid), 1e-4)
    end
end
@printf("  n = 0: slope estimate would give %.3f vs exact 3.5255 → Eq. 13a is n ≥ 1 only\n", 2log(2) / (y_opt0(0) - 0.5))
for (n, x, ref) in [(0, 0.05, 1641), (1, 0.01, 22788), (1, 0.1, 306), (3, 0.05, 1005), (3, 0.5, 51)]
    check(13, "m_x formula n=$n x=$x (draft Table III $ref)", m_cross_fock_formula(n, x), m_cross_fock_exact(n, x), 0)
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 38]

# %%
let
    NS = 0:5
    Ys = collect(range(0.02, 7, length=350))
    fixed = Dict(n => tmap(Y -> D2(n, Y), Ys) for n in (0, 1, 3, 5))
    best = tmap(Y -> minimum(var_fock_cool(2, n, Y) for n in NS) / minimum(var_fock_cool(1, n, Y) for n in NS) - 1, Ys)
    fig, ax = subplots(figsize=W1)
    for (k, n) in enumerate([0, 1, 3, 5])
        ax.plot(Ys, fixed[n], color=COLORS[k], lw=1.1, label=latexstring("\\mathrm{fixed}\\ n=$n"))
    end
    ax.plot(Ys, best, color="k", lw=2.0, label=L"best $n\leq5$ in each protocol")
    ax.axhline(0, color="k", lw=0.7); ax.set_ylim(-0.5, 1.2)
    ax.set_xlabel(L"total cooling $\Gamma_c T$"); ax.set_ylabel(L"$\mathrm{Var}(M;2)/\mathrm{Var}(M;1)-1$")
    ax.legend(loc="lower left", fontsize=6.5)
    fig.tight_layout(); save_fig(fig, "eq13_fock_windows_best_n")
    cross = Ys[findfirst(<(0), best)]
    @printf("  with the best n per protocol, two rounds first win at ΓT ≈ %.2f and never lose again; the best n there is %d (two rounds) / %d (one exposure)\n",
            cross, NS[argmin([var_fock_cool(2, n, cross + 0.05) for n in NS])], NS[argmin([var_fock_cool(1, n, cross + 0.05) for n in NS])])
    check(13, "best-n crossover = vacuum value 3.5255 (grid spacing 0.02)", cross, 3.5255, 0.03; rel=false)
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 40]

# %%
println("(14) weak force, engine b = 1e-4 vs QCRB_0/f²")
for n in (0, 1, 3, 5), g in (0.1, 1.0, 3.0, 10.0)
    check(14, "n=$n Γφt=$g", engine_min(n, 0, 1e-4, g)[1], qcrb_weak(n, g), 5e-5)
end
println("(14b) mixed noise, Fock, weak force: engine vs Eq. 6 with f(Γ_L)")
for n in (0, 1, 3), (gp, gc, gh) in [(0.5, 0.2, 0.0), (1.0, 0.3, 0.1), (3.0, 1.0, 0.5), (0.2, 1.0, 0.2)]
    q, a = engine_min(n, 0, 1e-4, gp, gc, gh)
    th = refined_min(x -> qcrb_mixed(x, n, gp, gc, gh), A_GRID)[1]
    check("14b", "n=$n (Γφ,Γc,Γh)=($gp,$gc,$gh)", q, th, 5e-5)
end

# %%
println("(14c) squeezed / any state, pure dephasing, weak force: engine vs exact series, and the naive QCRB_0(r)/f²")
let
    fig, ax = subplots(figsize=W1)
    gs = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0]
    al14 = collect(0.05:0.01:2.99)
    for (k, (lab, n, r)) in enumerate([("Fock n = 1", 1, 0.0), ("squeezed vacuum, sinh²r = 1", 0, asinh(1.0)), ("squeezed Fock n=1, r = 0.4", 1, 0.4)])
        d = choose_d(n, r, 0)
        while (v = squeezed_fock_frame(n, r, d); sum(abs2, v[end-3:end]) > 1e-10); d += 6; end
        rho0 = outer(squeezed_fock_frame(n, r, d))
        ser, engv, naive = Float64[], Tuple{Float64,Float64}[], Float64[]
        for g in gs
            s_min = min_weak_series(rho0, g)[1]
            push!(ser, s_min); push!(naive, Q0(n, r) / f(g)^2)
            if g in (0.0, 0.1, 0.4, 1.0, 2.0)
                q, _ = engine_min(n, r, 1e-4, g; alphas=al14); push!(engv, (g, q))
                check("14c", "series = engine, $lab, Γφt=$g", s_min, q, 5e-5)
            end
        end
        ax.semilogy(gs, ser, color=COLORS[k], label=replace(lab, "sinh²r" => "\$\\sinh^2 r\$"))
        ax.semilogy(gs, naive, ":", color=COLORS[k], lw=1.1)
        ax.semilogy(first.(engv), last.(engv), "o", mfc="white", mec=COLORS[k])
        @printf("  %s: at Γφt = 2 series %.4f vs naive QCRB_0(r)/f² %.4f  (factor %.2f)\n", lab, ser[end], naive[end], ser[end] / naive[end])
    end
    ax.set_xlabel(L"$\Gamma_\phi t_{sig}$"); ax.set_ylabel(L"min QCRB ($b\to0$)")
    ax.legend(title=L"lines: Eq. (14c); dotted: $\mathrm{QCRB}_0(r)/f^2$", title_fontsize=6.5)
    fig.tight_layout(); save_fig(fig, "eq14c_squeezed_weak_force")
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 43]

# %%
const AL45 = collect(0.05:0.01:4.49)
let
    jobs = [(X, b, n) for X in (10.0, 30.0, 100.0, 300.0) for b in (0.3, 1.0) for n in (0, 5)]
    res = tmap(j -> engine_min(j[3], 0, j[2], j[1], 0, 0; alphas=AL45)[1], jobs)
    global QE = Dict(jobs[i] => res[i] for i in eachindex(jobs)); global ROWS15 = []
    for (i, (X, b, n)) in enumerate(jobs)
        q = res[i]
        qs = 1 / maximum(qfi_strong(a, n, X, b) for a in 0.05:0.002:4.498)
        push!(ROWS15, (X / (4b^2 * (n + 1)), q / qs, X, b, n))
        @printf("  X=%5.0f b=%g n=%d: X/(4b²(n+1)) = %7.1f  engine %.4g  Eq.15 %.4g  ratio %.3f\n", X, b, n, ROWS15[end][1], q, qs, q / qs)
    end
    for (X, b, n, ref) in [(10.0, 0.3, 0, 14.3), (10.0, 0.3, 5, 2.574), (30.0, 1.0, 5, 27.11), (100.0, 0.3, 0, 1107)]
        check(15, "engine = 1127 Julia engine, X=$X b=$b n=$n (1127 prints 4 digits)", QE[(X, b, n)], ref, 2e-3)
    end
    for (z, ratio, X, b, n) in ROWS15
        z > 100 && check(15, @sprintf("engine/Eq.15 → 1 where X/(4b²(n+1)) = %.0f (X=%s, b=%s, n=%d)", z, X, b, n), ratio, 1.0, 0.05)
    end
    fig, ax = subplots(figsize=W1)
    for (k, n) in enumerate((0, 5)), (mk, bb) in (("o", 0.3), ("s", 1.0))
        zz = sort([(z, rt) for (z, rt, X, b_, nn) in ROWS15 if nn == n && b_ == bb])
        ax.semilogx(first.(zz), last.(zz), mk, color=COLORS[k], label="n = $n, b = $bb")
    end
    ax.axhline(1, color="k", lw=0.7); ax.set_xlabel(L"$X/(4b^2(n+1))$"); ax.set_ylabel("engine / Eq. (15)"); ax.legend()
    fig.tight_layout(); save_fig(fig, "eq15_strong_validity")
end

# %%
# draft Table IV, row 1: X = 300, b = 0.3, best n <= 5 in each protocol; draft R = 1.75, 2.46, 3.71 at m = 2, 3, 5
let X = 300.0, b = 0.3
    afine = 0.05:0.002:4.498
    jobs = vcat([(1, n) for n in 0:5], [(m, n) for m in (2, 3, 5) for n in 0:5])
    jobs = sort(jobs, by=j -> -j[1])
    res = Dict(zip(jobs, tmap(j -> engine_min(j[2], 0, j[1] * b, j[1] * X, 0, 0; alphas=AL45)[1], jobs)))
    qA = minimum(res[(1, n)] for n in 0:5)
    for (m, ref) in [(2, 1.75), (3, 2.46), (5, 3.71)]
        qBs = [res[(m, n)] for n in 0:5]
        Re = (qA / m) / (minimum(qBs) / m^2)
        FA = maximum(qfi_strong_AB(a, n, X, b, m)[1] for n in 0:5 for a in afine)
        FB = maximum(qfi_strong_AB(a, n, X, b, m)[2] for n in 0:5 for a in afine)
        @printf("  m = %d: engine R = %.3f (best n in B = %d), Eq. 15 R = %.3f, draft Table IV %s\n", m, Re, argmin(qBs) - 1, FB / FA, ref)
        check(15, "Table IV row 1, engine R(m=$m)", Re, ref, 0.02)
        check(15, "Eq. 15 R(m=$m) within 3% of the engine", FB / FA, Re, 0.03)
    end
end

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 46]

# %% [markdown-from 1226_paper_blueprint_verification.ipynb 47]

# %%
let
    @printf("%5s | %-78s | %8s | ok\n", "eq", "check", "err")
    for c in CHECKS
        @printf("%5s | %-78s | %8.1e | %s\n", c.eq, first(c.what, 78), c.err, c.ok ? "ok" : "FAIL")
    end
    eqs = unique(c.eq for c in CHECKS); bad = filter(c -> !c.ok, CHECKS)
    println("\n$(length(CHECKS) - length(bad)) / $(length(CHECKS)) checks passed;  per equation: ",
            join(["$e: $(count(c -> c.eq == e, CHECKS))" for e in eqs], ", "))
    for c in bad; println("FAILED: ", c); end
    q(s) = "\"" * replace(s, "\"" => "\"\"") * "\""
    open(joinpath(DATA_DIR, "julia_checks.csv"), "w") do io
        println(io, "index,eq,check,got,ref,err,tol,mode,ok")
        for (i, c) in enumerate(CHECKS)
            println(io, join([i, q(c.eq), q(c.what), repr(c.got), repr(c.ref), repr(c.err), repr(c.tol), c.rel ? "rel" : "abs", c.ok], ","))
        end
    end
    println("checks written to data/1226/julia_checks.csv; plots in ", PLOT_DIR, ": ", join(sort(filter(endswith(".pdf"), readdir(PLOT_DIR))), ", "))
end
