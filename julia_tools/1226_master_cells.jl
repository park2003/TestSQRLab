# %% [markdown]
# # 1226 Part 2 — Independent master-equation checks (QuantumOptics.jl)
#
# For 2–3 parameter points per equation we solve Eq. (1) directly with `timeevolution.master`. Nothing here reuses the engine.
#
# * drive $\hat H = i b(\hat a^\dagger - \hat a)$ for $t_{sig} = 1$ (engine frame: $\dot\rho = b[\hat G,\rho]$, $\hat G = \hat a^\dagger - \hat a$);
# * jump operators $\sqrt{\Gamma_c}\,\hat a$, $\sqrt{\Gamma_h}\,\hat a^\dagger$, $\sqrt{\Gamma_\phi}\,\hat n$;
# * initial state $\hat S(r)|n\rangle$; ODE tolerances reltol $10^{-11}$, abstol $10^{-13}$;
# * $\partial\rho/\partial b$ by a central difference, step $h = 10^{-4}\max(1, b)$;
# * then the SPLIT ($\hat U = |+\rangle\langle+|\hat D(i\alpha) + |-\rangle\langle-|\hat D(-i\alpha)$ on $|\uparrow\rangle\otimes\rho$)
#   and MEASURE (QFI of the $2\times2$ spin state, eigen-decomposition definition) steps are applied explicitly.
#
# The Fock cutoff is the engine's adaptive cutoff plus 8 levels. The minimum over $\alpha$ is refined by golden
# section. Pass criterion: relative difference from the engine $< 10^{-4}$ ($< 10^{-3}$ for strong dephasing).
# The engine carries the known Strang residual $\approx 2.3\times10^{-5}$.

# %%
include(joinpath(@__DIR__, "julia_tools", "nb_setup.jl"))
using QuantumOptics
println("QuantumOptics ", pkgversion(QuantumOptics), ", ", Threads.nthreads(), " threads")

"""ρ(b) and ∂ρ/∂b from QuantumOptics.master (Eq. 1), central difference in b."""
function qo_state(n, r, b, Gp, Gc, Gh; d, h=1e-4 * max(1, b))
    fb = FockBasis(d - 1)
    a = destroy(fb); ad = create(fb); nn = number(fb)
    ρ0 = dm(Ket(fb, complex.(squeezed_fock_frame(n, r, d))))
    J = typeof(a)[]; rates = Float64[]
    Gc > 0 && (push!(J, a); push!(rates, Gc))
    Gh > 0 && (push!(J, ad); push!(rates, Gh))
    Gp > 0 && (push!(J, nn); push!(rates, Gp))
    function solve(bb)
        H = im * bb * (ad - a)
        _, ρt = isempty(J) ? timeevolution.master([0.0, 1.0], ρ0, H, J; reltol=1e-11, abstol=1e-13) :
                             timeevolution.master([0.0, 1.0], ρ0, H, J; rates=rates, reltol=1e-11, abstol=1e-13)
        return ρt[end].data
    end
    ρ = solve(b); dρ = (solve(b + h) .- solve(b - h)) ./ (2h)
    return ρ, dρ
end

"""SPLIT + MEASURE explicitly: QCRB = 1/QFI of the 2×2 spin state after the SDF."""
qcrb_split(ρ, dρ, α) = 1 / qfi_eigen(sdf_spin_state(ρ, α; frame=:engine), sdf_spin_state(dρ, α; frame=:engine))

# %% [markdown]
# ## The parameter points
#
# | group | points |
# |---|---|
# | Eq. 6 (thermal, finite b, squeezed Fock) | cooling + heating; hot bath $\Gamma_c = \Gamma_h$; net cooling with heating at $b = 1$ |
# | Eq. 14 (weak force, $b = 10^{-4}$) | $n = 0, 1, 3$ under pure dephasing |
# | Eq. 14b (weak force, mixed noise) | three $(\Gamma_\phi, \Gamma_c, \Gamma_h)$ mixes |
# | Eq. 14c (squeezed vacuum $\sinh^2 r = 1$, weak force) | $\Gamma_\phi t = 0.4, 1, 2$ |
# | Eq. 15 (strong dephasing) | $X = 30$ ($b = 1, n = 5$), $X = 100$ ($b = 0.3$ and $1$, $n = 0$) |
# | General (Table I: finite signal, intermediate dephasing) | $n = 1, b = 0.8, \Gamma_\phi t = 2$; the 1104 point $n = 1, b = 2$, $(1.611, 0.221, 0.044)$; squeezed $n = 1, r = 0.3$, all three noises |

# %%
rs1 = asinh(1.0)
POINTS = [
    ("6", "squeezed n=1, cooling + heating", 1, 0.3, 0.5, 0.0, 0.4, 0.1),
    ("6", "squeezed n=3, hot bath", 3, 0.5, 0.7, 0.0, 0.2, 0.2),
    ("6", "squeezed n=2, heating, b=1", 2, 0.3, 1.0, 0.0, 0.6, 0.3),
    ("14", "n=0, Γφt=0.5", 0, 0.0, 1e-4, 0.5, 0.0, 0.0),
    ("14", "n=1, Γφt=1", 1, 0.0, 1e-4, 1.0, 0.0, 0.0),
    ("14", "n=3, Γφt=3", 3, 0.0, 1e-4, 3.0, 0.0, 0.0),
    ("14b", "n=0, (0.5, 0.2, 0)", 0, 0.0, 1e-4, 0.5, 0.2, 0.0),
    ("14b", "n=1, (1.0, 0.3, 0.1)", 1, 0.0, 1e-4, 1.0, 0.3, 0.1),
    ("14b", "n=3, (3.0, 1.0, 0.5)", 3, 0.0, 1e-4, 3.0, 1.0, 0.5),
    ("14c", "sq. vacuum sinh²r=1, Γφt=0.4", 0, rs1, 1e-4, 0.4, 0.0, 0.0),
    ("14c", "sq. vacuum sinh²r=1, Γφt=1", 0, rs1, 1e-4, 1.0, 0.0, 0.0),
    ("14c", "sq. vacuum sinh²r=1, Γφt=2", 0, rs1, 1e-4, 2.0, 0.0, 0.0),
    ("15", "X=30, b=1, n=5", 5, 0.0, 1.0, 30.0, 0.0, 0.0),
    ("15", "X=100, b=0.3, n=0", 0, 0.0, 0.3, 100.0, 0.0, 0.0),
    ("15", "X=100, b=1, n=0", 0, 0.0, 1.0, 100.0, 0.0, 0.0),
    ("General", "n=1, b=0.8, Γφt=2", 1, 0.0, 0.8, 2.0, 0.0, 0.0),
    ("General", "n=1, b=2, 1104 point", 1, 0.0, 2.0, 1.611, 0.221, 0.0441),
    ("General", "sq. n=1 r=0.3, b=0.6, (0.8, 0.4, 0.1)", 1, 0.3, 0.6, 0.8, 0.4, 0.1),
]
"closed form for the point (nothing for the General row)"
function closed_form(eq, n, r, b, gp, gc, gh)
    eq == "6" && return min_qcrb_th(n, r, gc, gh)[1]
    eq == "14" && return qcrb_weak(n, gp)
    eq == "14b" && return refined_min(x -> qcrb_mixed(x, n, gp, gc, gh), A_GRID)[1]
    if eq == "14c"
        d = choose_d(n, r, 0); while (v = squeezed_fock_frame(n, r, d); sum(abs2, v[end-3:end]) > 1e-10); d += 6; end
        return min_weak_series(outer(squeezed_fock_frame(n, r, d)), gp)[1]
    end
    eq == "15" && return 1 / maximum(qfi_strong(a, n, gp, b) for a in 0.05:0.002:4.498)
    return NaN
end

function run_point(p)
    eq, lab, n, r, b, gp, gc, gh = p
    al = eq == "15" ? collect(0.05:0.01:4.49) : A_GRID
    t0 = time()
    q_eng, a_eng = engine_min(n, r, b, gp, gc, gh; alphas=al)
    ρe, _ = engine_state(n, r, b, gp, gc, gh); d = size(ρe, 1) + 8
    t_eng = time() - t0; t0 = time()
    ρ, dρ = qo_state(n, r, b, gp, gc, gh; d=d)
    q_qo_at = qcrb_split(ρ, dρ, a_eng)                                      # explicit SPLIT + MEASURE at the engine's α
    a_qo, q_qo_min = golden(x -> qcrb_at(ρ, dρ, x; frame=:engine), max(0.02, a_eng - 0.05), a_eng + 0.05)
    q_qo_min = min(q_qo_min, qcrb_split(ρ, dρ, a_qo))
    t_qo = time() - t0
    cf = closed_form(eq, n, r, b, gp, gc, gh)
    tol = eq == "15" ? 1e-3 : 1e-4
    dev = abs(q_qo_min / q_eng - 1)
    return (eq=eq, label=lab, n=n, r=r, b=b, gp=gp, gc=gc, gh=gh, d=d, a_eng=a_eng, a_qo=a_qo, q_eng=q_eng, q_qo_at=q_qo_at,
            q_qo_min=q_qo_min, cf=cf, dev=dev, dev_at=abs(q_qo_at / q_eng - 1), tol=tol, ok=dev < tol, t_eng=t_eng, t_qo=t_qo)
end

# %%
t_all = @elapsed RES = tmap(run_point, POINTS)
@printf("%-8s %-38s %4s | %11s %11s %11s | %9s %9s | %11s %9s | %s\n", "eq", "point", "d", "engine", "QO (min α)", "QO at α_eng",
        "|Δ|/eng", "tol", "closed form", "CF/QO−1", "ok")
for r in RES
    @printf("%-8s %-38s %4d | %11.7g %11.7g %11.7g | %9.2e %9.0e | %11s %9s | %s\n", r.eq, r.label, r.d, r.q_eng, r.q_qo_min, r.q_qo_at,
            r.dev, r.tol, isnan(r.cf) ? "—" : @sprintf("%.7g", r.cf), isnan(r.cf) ? "—" : @sprintf("%+.1e", r.cf / r.q_qo_min - 1), r.ok ? "ok" : "FAIL")
end
@printf("\n%d / %d points within tolerance; largest deviation %.2e (%s); wall time %.0f s\n", count(r -> r.ok, RES), length(RES),
        maximum(r.dev for r in RES), RES[argmax([r.dev for r in RES])].label, t_all)
write_csv("master_equation_checks.csv",
          ["eq", "point", "n", "r", "b", "Gphi_t", "Gc_t", "Gh_t", "cutoff", "alpha_engine", "alpha_qo", "qcrb_engine", "qcrb_qo_min",
           "qcrb_qo_at_alpha_engine", "closed_form", "rel_dev_engine_qo", "tol", "pass"],
          [(r.eq, r.label, r.n, r.r, r.b, r.gp, r.gc, r.gh, r.d, r.a_eng, r.a_qo, r.q_eng, r.q_qo_min, r.q_qo_at, r.cf, r.dev, r.tol, r.ok) for r in RES])

# %% [markdown]
# **Figure** (`new_master_equation_check.pdf`): relative difference between the QuantumOptics solution of Eq. (1) and
# the engine for every point, grouped by equation, with the two tolerances. Open markers show the closed form against
# QuantumOptics where one exists. Eq. 15 is an asymptotic form, so its closed-form markers sit near $10^{-2}$.

# %%
let
    groups = ["6", "14", "14b", "14c", "15", "General"]
    fig, ax = subplots(figsize=W1)
    for (gi, g) in enumerate(groups)
        rr = [r for r in RES if r.eq == g]
        xs = gi .+ range(-0.18, 0.18, length=length(rr))
        ax.semilogy(xs, [max(r.dev, 1e-12) for r in rr], "o", color=COLORS[1], ms=4.5, label=gi == 1 ? "QuantumOptics vs engine" : nothing)
        cf = [(x, abs(r.cf / r.q_qo_min - 1)) for (x, r) in zip(xs, rr) if !isnan(r.cf)]
        isempty(cf) || ax.semilogy(first.(cf), [max(c, 1e-12) for c in last.(cf)], "s", mfc="none", mec=COLORS[2], ms=4.5,
                                   label=gi == 1 ? "closed form vs QuantumOptics" : nothing)
    end
    ax.axhline(1e-4, color=COLORS[6], ls="--", lw=0.9); ax.axhline(1e-3, color=COLORS[6], ls=":", lw=0.9)
    ax.text(0.6, 1.25e-4, L"$10^{-4}$", fontsize=6.5, color=COLORS[6]); ax.text(0.6, 1.25e-3, L"$10^{-3}$ (strong deph.)", fontsize=6.5, color=COLORS[6])
    ax.set_xticks(1:length(groups)); ax.set_xticklabels(["Eq. 6", "Eq. 14", "14b", "14c", "Eq. 15", "General"])
    ax.set_xlim(0.4, length(groups) + 0.6); ax.set_ylim(1e-11, 0.2); ax.set_ylabel("relative difference")
    ax.legend(loc="upper left"); ax.grid(axis="x", alpha=0)
    fig.tight_layout(); save_fig(fig, "new_master_equation_check")
end
