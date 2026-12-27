# %% [markdown]
# # 1226 Part 3 — Realistic readout and trap parameters (IonSim)
#
# Follows `1120_ionsim_check.ipynb`: one $^{40}$Ca$^+$ ion, S$_{1/2}(m=-1/2)$ ↔ D$_{5/2}(m=-5/2)$ at 729 nm, axial mode
# $\nu/2\pi = 1.9$ MHz, $\vec k = (\hat x + \hat z)/\sqrt2$, Lamb–Dicke parameter $\eta = 0.0497$. The ideal
# instantaneous SPLIT is replaced by a **bichromatic SDF pulse of finite duration $\tau$**: red and blue sidebands at
# $\mp\nu$, with laser phases calibrated as in 1120 so that the displacement is along the readout axis. The SIGNAL step is the engine.
#
# **What changes when the pulse has a finite length?** Without motional noise there are two pulse-length effects, and
# one constant offset:
# 1. **The force keeps acting during the pulse.** $\hat H_F = i\kappa(\hat a^\dagger - \hat a)$ with $\kappa = b/t_{sig}$
#    (resonant force, static in the interaction picture). It does not commute with the SDF. The error scales with $\tau/t_{sig}$
#    and vanishes as $\tau\to0$.
# 2. **Off-resonant carrier and counter-rotating terms** (`rwa_cutoff = Inf`). For a fixed readout $\alpha = g\tau$,
#    a shorter pulse needs a larger Rabi frequency, $\Omega = 2\alpha/(\eta\tau)$, and these errors grow as $(\Omega/\nu)^2$.
# 3. **Debye–Waller offset** (all orders of $\eta$ in IonSim's displacement matrix elements). The sideband coupling
#    depends on $n$, so the SDF is not an exact displacement. This offset does not depend on $\tau$; 1120 found
#    −0.07 % ($n=0$), −0.16 % ($n=1$) and −1.6 % ($n=3$).
#
# Variants: **A** RWA (`rwa_cutoff = 1e5`, `lamb_dicke_order = 1`) + force; **B** full laser model (`rwa_cutoff = Inf`,
# `lamb_dicke_order = 3`) + force; **C** full laser, no force (isolates the carrier); **D** = B + motional noise during
# the pulse at the 1104 rates $(\Gamma_\phi, \Gamma_c, \Gamma_h) = (365, 50, 10)$ s$^{-1}$ (Part 3.2).
# Reference: the ideal instantaneous split at the same $\alpha$ (the engine's optimal readout). $t_{sig} = 1$ ms.

# %%
include(joinpath(@__DIR__, "julia_tools", "nb_setup.jl"))
using QuantumOptics, IonSim
const TRAP_FREQ = 19e5
const K_VEC = (x̂ + ẑ) / √2
const EPS_VEC = ŷ
const B_FIELD = 1e-13
const HBAR = 1.0545718e-34; const AMU = 1.66053906e-27; const M_CA = 39.96259 * AMU
new_ion() = Ca40([("S1/2", -1/2, "g"), ("D5/2", -5/2, "e")])
function make_chain(d)
    ion = new_ion()
    chain = LinearChain(ions=[ion], comfrequencies=(x=3e6, y=3e6, z=TRAP_FREQ), selectedmodes=(; z=[1]))
    mode = zmodes(chain)[1]; modecutoff!(mode, d - 1)
    return (ion=ion, chain=chain, mode=mode)
end
const S0 = make_chain(21)
const LAMBDA = transitionwavelength(S0.ion, ("g", "e"), Chamber(iontrap=S0.chain, B=B_FIELD, Bhat=ẑ))
const ETA = ((2π / LAMBDA) / sqrt(2)) * sqrt(HBAR / (2 * M_CA * 2π * TRAP_FREQ))
function rabi(I::Real)
    L = Laser(I=I, k=K_VEC, ϵ=EPS_VEC, λ=LAMBDA)
    return abs(IonSim.matrixelement(S0.ion, ("g", "e"), I, polarization(L), wavevector(L), (; x=0.0, y=0.0, z=1.0))) * 2π
end
sdf_rate(I::Real) = ETA * rabi(I) / 2
function sdf_chamber(s, I_R::Real; a::Real=0.0)
    ϕr = (π - 2a) / 2; ϕb = ϕr + 2a
    Lr = Laser(Δ=-TRAP_FREQ, ϕ=ϕr, I=I_R, k=K_VEC, ϵ=EPS_VEC, λ=LAMBDA)
    Lb = Laser(Δ= TRAP_FREQ, ϕ=ϕb, I=I_R, k=K_VEC, ϵ=EPS_VEC, λ=LAMBDA)
    return Chamber(iontrap=s.chain, B=B_FIELD, Bhat=ẑ, lasers=[Lr, Lb])
end
mode_op(s, x::AbstractMatrix) = DenseOperator(s.mode, s.mode, Matrix{ComplexF64}(x))
@printf("η = %.4f, λ = %.3f nm, ν/2π = %.2f MHz\n", ETA, LAMBDA * 1e9, TRAP_FREQ / 1e6)

# SDF calibration, as in 1120 section 4: the laser phase that puts the displacement on the readout axis, and the rate
const I_CAL = 1e5
function sdf_displacement(I_R, a; α_nom=0.5, rwa=1e5)
    s = S0
    h = hamiltonian(sdf_chamber(s, I_R; a=a), timescale=1e-6, rwa_cutoff=rwa)
    t_us = α_nom / sdf_rate(I_R) * 1e6
    ψ0 = normalize(s.ion["g"] - s.ion["e"]) ⊗ fockstate(s.mode, 0)
    _, sol = timeevolution.schroedinger_dynamic([0.0, t_us], ψ0, h; reltol=1e-10, abstol=1e-12)
    A = dense(identityoperator(s.ion["g"].basis)) ⊗ mode_op(s, QuantumOptics.destroy(FockBasis(20)).data)
    return expect(A, sol[end])
end
z0 = sdf_displacement(I_CAL, 0.0); z1 = sdf_displacement(I_CAL, 0.3)
slope = rem2pi(angle(z1) - angle(z0), RoundNearest) / 0.3
const A_STAR = rem(π / 2 - angle(z0), π, RoundNearest) / slope
zs = sdf_displacement(I_CAL, A_STAR); ratio = abs(zs) / 0.5
const G_SCALE = abs(ratio - 1) > 0.05 ? ratio : 1.0
@printf("calibration: A_STAR = %+.4f, ⟨a⟩ = %+.4f %+.4fi (direction %.1f°), |⟨a⟩|/α = %.4f (e^{-η²/2} = %.4f), G_SCALE = %.3f\n",
        A_STAR, real(zs), imag(zs), rad2deg(angle(zs)), ratio, exp(-ETA^2 / 2), G_SCALE)
I_for(g_us) = I_CAL * (g_us / (G_SCALE * sdf_rate(I_CAL) * 1e-6))^2          # g ∝ √I

bloch(ρs::AbstractMatrix) = [2real(ρs[1, 2]), -2imag(ρs[1, 2]), real(ρs[1, 1] - ρs[2, 2])]
qfi_bloch(r, dr) = dot(dr, dr) + dot(r, dr)^2 / max(1 - dot(r, r), 1e-300)
qcrb_spin(R, dR) = 1 / qfi_bloch(bloch(ptrace(R, 2).data), bloch(ptrace(dR, 2).data))

"""QCRB after a finite SDF pulse of length τ_us [μs] reading out α. ρm, dρm: motional state after the signal (engine).
force: κ = b/t_sig acts during the pulse; rates [s⁻¹] act on the mode during the pulse."""
function pulse_qcrb(ρm, dρm, α, τ_us; b, t_sig=1e-3, rwa=Inf, ldo=3, force=true, rates=(0.0, 0.0, 0.0), h=1e-4)
    d = size(ρm, 1); s = make_chain(d)
    g_us = α / τ_us
    H = hamiltonian(sdf_chamber(s, I_for(g_us); a=A_STAR), timescale=1e-6, rwa_cutoff=rwa, lamb_dicke_order=ldo)
    Iion = dense(identityoperator(s.ion["g"].basis)); fb = FockBasis(d - 1)
    a = SparseOperator(Iion ⊗ mode_op(s, QuantumOptics.destroy(fb).data))
    G = im * (dagger(a) - a)                                   # H_F = κ i(a† − a)  ⇒  D(κ t) along +real (engine frame)
    Γφ, Γc, Γh = rates
    J = typeof(a)[]
    Γφ > 0 && push!(J, sqrt(Γφ * 1e-6) * SparseOperator(Iion ⊗ mode_op(s, QuantumOptics.number(fb).data)))
    Γc > 0 && push!(J, sqrt(Γc * 1e-6) * a)
    Γh > 0 && push!(J, sqrt(Γh * 1e-6) * dagger(a))
    Jd = dagger.(J)
    P = dm(s.ion["g"])
    function evolve(ρ0, bb)
        κ_us = force ? bb / t_sig * 1e-6 : 0.0
        HF = κ_us * G
        fdyn(t, ρ) = (H(t, ρ) + HF, J, Jd)
        _, Rs = timeevolution.master_dynamic([0.0, τ_us], P ⊗ mode_op(s, ρ0), fdyn; reltol=1e-10, abstol=1e-12)
        return Rs[end]
    end
    if force
        R = evolve(ρm, b)
        dR = (evolve(ρm .+ h .* dρm, b + h) - evolve(ρm .- h .* dρm, b - h)) / (2h)
    else
        R = evolve(ρm, b); dR = evolve(dρm, b)
    end
    return qcrb_spin(R, dR)
end

# %% [markdown]
# ## 3.1–3.2 Finite SDF pulse: Eqs. 2, 6 and 14
#
# * Eq. 2 point: $n = 2$, $r = 0.3$, $b = 0.7$, $(\Gamma_\phi, \Gamma_c, \Gamma_h)t = (0.8, 0.3, 0.1)$;
# * Eq. 6 point: $n = 1$, $r = 0.3$, $b = 0.5$, $(\Gamma_c, \Gamma_h)t = (0.4, 0.1)$;
# * Eq. 14 point: $n = 1$, weak force $b = 10^{-4}$, $\Gamma_\phi t = 1$.
#
# Pulse lengths $\tau$ from 2 μs to 1 ms ($\Omega/\nu$ from about 0.8 down to $1.6\times10^{-3}$ at $\alpha \approx 0.5$).

# %%
CASES = [("Eq. 2", 2, 0.3, 0.7, 0.8, 0.3, 0.1), ("Eq. 6", 1, 0.3, 0.5, 0.0, 0.4, 0.1), ("Eq. 14", 1, 0.0, 1e-4, 1.0, 0.0, 0.0)]
TAUS = [2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
const RATES_1104 = (365.0, 50.0, 10.0)
VARIANTS = [(:A, (rwa=1e5, ldo=1, force=true, rates=(0.0, 0.0, 0.0))),
            (:B, (rwa=Inf, ldo=3, force=true, rates=(0.0, 0.0, 0.0))),
            (:C, (rwa=Inf, ldo=3, force=false, rates=(0.0, 0.0, 0.0))),
            (:D, (rwa=Inf, ldo=3, force=true, rates=RATES_1104)),
            (:eta, (rwa=1e5, ldo=1, force=false, rates=(0.0, 0.0, 0.0)))]
STATES = Dict()
for (lab, n, r, b, gp, gc, gh) in CASES
    q, α = engine_min(n, r, b, gp, gc, gh)
    ρ, dρ = engine_state(n, r, b, gp, gc, gh)
    d = size(ρ, 1) + 10
    ρp = zeros(d, d); ρp[1:size(ρ, 1), 1:size(ρ, 1)] .= ρ; dρp = zeros(d, d); dρp[1:size(ρ, 1), 1:size(ρ, 1)] .= dρ
    qid = qcrb_at(ρp, dρp, α; frame=:engine)
    STATES[lab] = (ρ=ρp, dρ=dρp, α=α, q=qid, b=b, n=n)
    @printf("%-6s n=%d r=%.1f b=%g: engine min QCRB %.6g at α = %.4f (cutoff %d); Ω/ν at τ = 2 μs, 1 ms: %.3f, %.2e\n", lab, n, r, b, qid, α, d,
            2α / (ETA * 2e-6) / (2π * TRAP_FREQ), 2α / (ETA * 1e-3) / (2π * TRAP_FREQ))
end
jobs = [(lab, τ, v) for (lab,) in CASES for τ in TAUS for v in VARIANTS if !(v[1] == :eta && τ ∉ (100.0,))]
jobs = jobs[sortperm([-j[2] * (j[3][2].rwa == Inf ? 3 : 1) for j in jobs])]     # long full-model pulses first
t_run = @elapsed vals = tmap(jobs) do (lab, τ, (vn, kw))
    st = STATES[lab]
    pulse_qcrb(st.ρ, st.dρ, st.α, τ; b=st.b, kw...)
end
PULSE = Dict((j[1], j[2], j[3][1]) => v for (j, v) in zip(jobs, vals))
@printf("%d IonSim pulses in %.0f s\n", length(jobs), t_run)

# %%
err(lab, τ, v) = PULSE[(lab, τ, v)] / STATES[lab].q - 1
for (lab,) in CASES
    @printf("\n%s (ideal QCRB %.6g; Debye–Waller offset, RWA, no force, τ = 100 μs: %+.3f%%)\n", lab, STATES[lab].q, 100err(lab, 100.0, :eta))
    @printf("  %8s | %10s %10s %10s %10s | %12s\n", "τ (μs)", "A: RWA+F", "B: full+F", "C: full", "D: B+noise", "D/B − 1")
    for τ in TAUS
        @printf("  %8.0f | %+9.3f%% %+9.3f%% %+9.3f%% %+9.3f%% | %+11.3f%%\n", τ, 100err(lab, τ, :A), 100err(lab, τ, :B), 100err(lab, τ, :C),
                100err(lab, τ, :D), 100 * (PULSE[(lab, τ, :D)] / PULSE[(lab, τ, :B)] - 1))
    end
end
"""largest τ (log-interpolated) below which |error| < tol, scanning down from long pulses; and the shortest grid τ still < tol"""
function tau_window(lab, v; tol=0.01)
    e = [abs(err(lab, τ, v)) for τ in TAUS]
    ok = e .< tol
    any(ok) || return (NaN, NaN)
    kmax = findlast(ok)
    τhi = kmax == length(TAUS) ? TAUS[end] : exp(log(TAUS[kmax]) + (log(tol) - log(e[kmax])) / (log(e[kmax+1]) - log(e[kmax])) * (log(TAUS[kmax+1]) - log(TAUS[kmax])))
    kmin = kmax; while kmin > 1 && ok[kmin-1]; kmin -= 1; end
    τlo = kmin == 1 ? TAUS[1] : exp(log(TAUS[kmin-1]) + (log(tol) - log(e[kmin-1])) / (log(e[kmin]) - log(e[kmin-1])) * (log(TAUS[kmin]) - log(TAUS[kmin-1])))
    return (τlo, τhi)
end
println("\nPulse-length window with |QCRB/QCRB_ideal − 1| < 1% (t_sig = 1 ms):")
WIN = Dict()
for (lab,) in CASES, v in (:A, :B, :D)
    WIN[(lab, v)] = tau_window(lab, v)
    @printf("  %-6s variant %s: %6.1f μs ≤ τ ≤ %6.1f μs   (τ/t_sig ≤ %.3f)\n", lab, v, WIN[(lab, v)]..., WIN[(lab, v)][2] / 1e3)
end
rows = [(lab, τ, String(v), PULSE[(lab, τ, v)], STATES[lab].q, err(lab, τ, v), 2STATES[lab].α / (ETA * τ * 1e-6) / (2π * TRAP_FREQ))
        for (lab,) in CASES for τ in TAUS for v in (:A, :B, :C, :D)]
append!(rows, [(lab, 100.0, "eta_only", PULSE[(lab, 100.0, :eta)], STATES[lab].q, err(lab, 100.0, :eta), 2STATES[lab].α / (ETA * 1e-4) / (2π * TRAP_FREQ)) for (lab,) in CASES])
write_csv("ionsim_finite_sdf.csv", ["case", "tau_us", "variant", "qcrb_pulse", "qcrb_ideal", "rel_error", "Omega_over_nu"], rows)
write_csv("ionsim_finite_sdf_windows.csv", ["case", "variant", "tau_min_us", "tau_max_us"], [(k[1], String(k[2]), v[1], v[2]) for (k, v) in sort(collect(WIN), by=string)])

# %% [markdown]
# **Figure** (`new_finite_sdf_pulse.pdf`). (a) $|\mathrm{QCRB}_{pulse}/\mathrm{QCRB}_{ideal} - 1|$ against the pulse
# length, for the full laser model with the force on (variant B, solid) and the RWA model (A, dashed). The grey band marks 1 %.
# (b) Extra error from motional noise during the pulse at the 1104 rates, $\mathrm{QCRB}_D/\mathrm{QCRB}_B - 1$.

# %%
let
    fig, ax = subplots(1, 2, figsize=W2)
    for (k, (lab,)) in enumerate(CASES)
        ax[1].loglog(TAUS, [abs(err(lab, τ, :B)) for τ in TAUS], "o-", color=COLORS[k], ms=3.5, label="$lab, full laser")
        ax[1].loglog(TAUS, [abs(err(lab, τ, :A)) for τ in TAUS], "--", color=COLORS[k], lw=1.0)
        ax[2].loglog(TAUS, [abs(PULSE[(lab, τ, :D)] / PULSE[(lab, τ, :B)] - 1) for τ in TAUS], "o-", color=COLORS[k], ms=3.5, label=lab)
    end
    ax[1].axhline(0.01, color=COLORS[6], ls=":", lw=1.0); ax[1].text(2.2, 0.012, "1%", fontsize=7, color=COLORS[6])
    ax[1].set_xlabel(L"SDF pulse length $\tau$ (μs)"); ax[1].set_ylabel(L"$|\mathrm{QCRB}_{pulse}/\mathrm{QCRB}_{ideal}-1|$")
    ax[1].legend(loc="upper center", title="solid: full laser; dashed: RWA", title_fontsize=6.5)
    ax[2].axhline(0.01, color=COLORS[6], ls=":", lw=1.0)
    ax[2].set_xlabel(L"SDF pulse length $\tau$ (μs)"); ax[2].set_ylabel("extra error from motional noise")
    ax[2].legend(loc="upper left", title=L"$(\Gamma_\phi,\Gamma_c,\Gamma_h)=(365,50,10)\,\mathrm{s}^{-1}$", title_fontsize=6.5)
    panel_labels!(ax); fig.tight_layout(); save_fig(fig, "new_finite_sdf_pulse")
end

# %% [markdown]
# ## 3.3 Trap mapping: 1104 rates with a 1 ms dead time
#
# $(\Gamma_\phi, \Gamma_c, \Gamma_h) = (365, 50, 10)$ s$^{-1}$, so $\Gamma_L = 405$ s$^{-1}$ and $d = \Gamma_L t_d = 0.405$
# for $t_d = 1$ ms. Each round spends $t_{sig}$ on signal and $t_d$ on reset and readout, as in the Eq. 12 model.
# For total budgets $T$ = 20, 50 and 200 ms the table gives:
# * **Eq. 12** (leaky law, vacuum; ignores the thermal change from $\Gamma_h$): the continuous optimum $x^*(d)$,
#   the floor, and the best integer $m$;
# * **Eq. 14b closed form, each $n \le 5$** (weak force, Fock state, full noise mix; this replaces Eqs. 11–13
#   when there is heating): best $m$, $t_{sig}$, Var$(M_{tot})$ with $M_{tot} = \kappa T$;
# * **engine at finite signal**, $M_{tot} = 0.3$ and $1$ (per-round $b = \kappa t_{sig}$), with $m$ scanned within ±3 of the closed-form optimum
#   (`PaperLib.round_plan_dead`, which extends 1125 `round_plan`).

# %%
const TD = 1e-3
ΓL = sum(RATES_1104 .* (1, 1, -1)); dd = ΓL * TD
@printf("Γ_L = %.0f s⁻¹, d = Γ_L t_d = %.3f: x*(d) = %.4f → t_sig* = %.3f ms; Var floor / (Y QCRB_0) = %.4f; Y_x(d) = %.3f → T_x = %.2f ms\n",
        ΓL, dd, ystar_dead(dd), ystar_dead(dd) / ΓL * 1e3, var_floor_dead(dd), Yx_dead(dd), Yx_dead(dd) / ΓL * 1e3)
TRAP = []
for T in (20e-3, 50e-3, 200e-3), td in (TD, 0.0)
    plans = [round_plan_dead(; Γφ=RATES_1104[1], Γc=RATES_1104[2], Γh=RATES_1104[3], T=T, t_dead=td, ns=0:5, M=M) for M in (0.3, 1.0)]
    rows = vcat(plans[1], filter(r -> startswith(String(r.method), "engine"), plans[2]))
    for r in rows; push!(TRAP, (T=T, td=td, r...)); end
end
@printf("%7s %5s | %-12s %2s | %5s %9s %11s %11s %8s\n", "T (ms)", "t_d", "method", "n", "m_opt", "t_sig(ms)", "Var(M_tot)", "1 round", "gain")
for r in TRAP
    @printf("%7.0f %5.1f | %-12s %2d | %5d %9.3f %11.4g %11.4g %8.3f\n", r.T * 1e3, r.td * 1e3, r.method, r.n, r.m_opt, r.t_sig * 1e3, r.Var, r.Var_single, r.gain)
end
# best n per method and budget
println("\nbest n (smallest Var(M_tot)) per budget, t_d = 1 ms:")
for T in (20e-3, 50e-3, 200e-3), meth in (:closed, Symbol("engine_M=0.3"), Symbol("engine_M=1.0"))
    rr = [r for r in TRAP if r.T == T && r.td == TD && r.method == meth]
    b = rr[argmin([r.Var for r in rr])]
    e12 = only([r for r in TRAP if r.T == T && r.td == TD && r.method == :eq12])
    @printf("  T = %3.0f ms, %-12s: n = %d, m = %d rounds of t_sig = %.2f ms, Var(M_tot) = %.4g  (Eq. 12 vacuum leaky law: m = %d, Var = %.4g)\n",
            T * 1e3, meth, b.n, b.m_opt, b.t_sig * 1e3, b.Var, e12.m_opt, e12.Var)
end
write_csv("trap_mapping.csv", ["T_tot_ms", "t_dead_ms", "method", "n", "m_opt", "t_sig_ms", "Var_Mtot", "Var_Mtot_one_round", "gain_vs_one_round"],
          [(r.T * 1e3, r.td * 1e3, String(r.method), r.n, r.m_opt, r.t_sig * 1e3, r.Var, r.Var_single, r.gain) for r in TRAP])
