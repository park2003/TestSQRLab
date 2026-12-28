# %% [markdown]
# # 1227 — The paper's protocol at published trap parameters (E1–E5)
#
# Protocol as in the 1226 notebooks: SIGNAL (drive + noise for $t_{sig}$) → SPLIT (instantaneous SDF) → MEASURE (QFI of the
# $2\times2$ spin state). Everything below uses `src/PaperLib.jl` (closed forms) and `src/engine_1127.jl` (the 1113/1127 engine);
# there is no second engine. The new closed-form pieces are short and are each checked against the engine or an exact
# Lindblad solution before they are used:
#
# * **Imperfect Fock preparation.** $\rho_0 = (1-\varepsilon_n)|n\rangle\langle n| + \varepsilon_n\rho_{th}(\bar n = 0.1)$ is
#   number-diagonal and the spin state is linear in $\rho_0$, so at $b\to0$ Eq. (6)/(14b) holds with
#   $L_n \to \sum_k p_k L_k$ (exact for any noise mix).
# * **Quasi-static Gaussian frequency noise.** A static offset $\delta$ rotates the state and the drive. Averaging the
#   channel over $\delta\sim N(0,s^2)$ at $b\to0$ gives, for any $\rho_0$, $C = \sum_\Delta S_\Delta e^{-\Delta^2 s^2/2}$ and
#   $\partial C = 4i\alpha\sum_\Delta S_\Delta h_\Delta$ with $S_\Delta = \sum_{j-k=\Delta} D_{kj}\sigma_{jk}$ ($\sigma$ = thermal-channel
#   output) and $h_\Delta = \int_0^1 e^{-Ku/2}\tfrac12[e^{-s^2(u-\Delta)^2/2}+e^{-s^2(u+\Delta)^2/2}]du$. For number-diagonal
#   states only $\Delta = 0$ survives: $f(\Gamma_\phi t + K) \to h_0 = \int_0^1 e^{-Ku/2 - s^2u^2/2}du$.
#
# Parameters (only these): E1 γ = 0.2 s⁻¹, T2 = 50 ms; E2 γ = 27 s⁻¹, T2 = 101.9 ms; E3 T2 = 1.55 ms, γ = 0;
# E4 (Γφ, Γc, Γh) = (365, 50, 10) s⁻¹; E5 placeholders. Γφ = 2/T2 (exponential dephasing), heating as a hot bath Γc = Γh = γ.
#
# Data: `data/1227/`; paper figures: `plots/1227/paper/`.

# %%
NB_DAY = "1227"
include(joinpath(@__DIR__, "julia_tools", "nb_setup.jl"))
const QUICK = get(ENV, "Q1227_QUICK", "0") == "1"
const PAPER27 = joinpath(ROOT, "plots", "1227", "paper"); mkpath(PAPER27)
save_paper(fig, name) = (save_fig(fig, name); cp(joinpath(PAPER_NEW, name * ".pdf"), joinpath(PAPER27, name * ".pdf"); force=true); nothing)
# empty the readout caches and hand freed memory back to the OS (glibc malloc_trim), so later cells start lean
clear_ro!() = (empty!(PaperLib.RO_FRAME); empty!(PaperLib.RO); GC.gc(true); ccall(:malloc_trim, Cint, (Csize_t,), 0); nothing)
const trprod = PaperLib.trprod
const XSTAR = Y_STAR                       # natural round: (1 + x)e^{−x/2} = 1, x* = 2.513
const TYPECOL = Dict("vacuum" => COLORS[1], "Fock" => COLORS[2], "squeezed vacuum" => COLORS[3], "squeezed Fock" => COLORS[5])
const TYPES = ["vacuum", "Fock", "squeezed vacuum", "squeezed Fock"]
CHECKS = NamedTuple[]
function check!(group, label, value, ref; tol=5e-5)
    rel = abs(value / ref - 1)
    push!(CHECKS, (group=group, label=label, value=value, ref=ref, rel=rel, tol=tol, pass=rel <= tol))
    @printf("  [%-4s] %-66s %.9g vs %.9g  rel %.1e  %s\n", group, label, value, ref, rel, rel <= tol ? "PASS" : "FAIL")
end
println("QUICK = $QUICK, threads = $(Threads.nthreads()), readout cache cap = $(get(ENV, "PAPERLIB_RO_CAP_MB", "700")) MB")

# --- states and preparation
energy(n, s) = n + (2n + 1) * s                     # ⟨n⟩ of S(r)|n⟩, s = sinh²r
rr(s) = asinh(sqrt(s))
stype(n, s) = s == 0 ? (n == 0 ? "vacuum" : "Fock") : (n == 0 ? "squeezed vacuum" : "squeezed Fock")
slabel(n, s) = s == 0 ? "|$n⟩" : @sprintf("S(r)|%d⟩, sinh²r=%.3g", n, s)
thermal_p(nb; kmax=14) = [nb^k / (1 + nb)^(k + 1) for k in 0:kmax]
"weights of (1 − ε)|n⟩⟨n| + ε ρ_th(nb), ε = 1 − Fⁿ"
function prep_weights(n, F; nb=0.1, kmax=14)
    ε = 1 - F^n; p = ε .* thermal_p(nb; kmax=max(kmax, n)); p[n+1] += 1 - ε; p
end
amax_r(r) = min(1.6exp(r) + 0.8, 6.0)               # readout range; larger α overflows displace_exact at d ≳ 250

# --- closed forms (b → 0)
"Eq. (6)/(14b) for a number-diagonal mixture Σ p_k|k⟩⟨k| (squeezed only with Γφ = 0)."
function qcrb_mix(a, p, r, gp, gc, gh)
    K, _ = thermal_dictionary(gc, gh)
    L = sum(p[k+1] * lag(k, 4a^2 * exp(-K - 2r)) for k in 0:length(p)-1)
    exp(4a^2 * B_var(r, gc, gh)) / (16a^2 * f(gp + K)^2 * L^2)
end
min_mix(p, r, gp, gc, gh) = refined_min(a -> qcrb_mix(a, p, r, gp, gc, gh), collect(0.02:0.01:amax_r(r)))
fockp(n) = (p = zeros(n + 1); p[end] = 1.0; p)

# --- engine wrappers (1127 engine; components summed for mixtures)
# readout matrices are cached per cutoff for d ≤ 150; above that (strong squeezing) they are built on the fly, since a
# cached set costs up to 300 MB and is rarely reused
function min_state(ρ, dρ, r; npts=60)
    al = collect(range(0.02, amax_r(r), length=npts))
    q = size(ρ, 1) <= 150 ? qcrb_curve(ρ, dρ, al) : [qcrb_at(ρ, dρ, a) for a in al]; q[isnan.(q)] .= Inf; k = argmin(q)
    a, v = golden(x -> (y = qcrb_at(ρ, dρ, x); isnan(y) ? Inf : y), al[max(k - 1, 1)], al[min(k + 1, end)]; it=size(ρ, 1) <= 150 ? 50 : 32)
    v < q[k] ? (v, a) : (q[k], al[k])
end
eng_min(n, s, b, gp, gc, gh) = (r = rr(s); (ρ, dρ) = engine_state(n, r, b, gp, gc, gh); min_state(ρ, dρ, r))
function engine_mix(p, r, b, gp, gc, gh; tolp=1e-9)
    sts = [(p[k+1], engine_state(k, r, b, gp, gc, gh)) for k in 0:length(p)-1 if p[k+1] > tolp]
    d = maximum(size(s[2][1], 1) for s in sts); ρ = zeros(d, d); dρ = zeros(d, d)
    for (w, (ρk, dk)) in sts
        m = size(ρk, 1); ρ[1:m, 1:m] .+= w .* ρk; dρ[1:m, 1:m] .+= w .* dk
    end
    ρ, dρ
end

# --- Eq. (14c) series (pure dephasing, b → 0, any ρ0)
function psi_d(n, r)
    d = choose_d(n, r, 0); while (v = squeezed_fock_frame(n, r, d); sum(abs2, v[end-3:end]) > 1e-10); d += 6; end
    d
end
function series_min_rho(rho0, r, x)
    rT, dr = weak_series_state(rho0, x)
    min_state(rT, dr, r)
end
function series_curve_state(n, s, xs)
    r = rr(s); d = psi_d(n, r); ψ = squeezed_fock_frame(n, r, d); rho0 = ψ * ψ'
    [series_min_rho(rho0, r, x)[1] for x in xs]
end

# --- quasi-static Gaussian frequency noise (b → 0)
const GL_U, GL_W = let N = 48                       # Gauss–Legendre on [0, 1]
    x = [cos(π * (i - 0.25) / (N + 0.5)) for i in 1:N]
    leg(x) = (p0 = ones(N); p1 = copy(x); for k in 2:N; p0, p1 = p1, ((2k - 1) .* x .* p1 .- (k - 1) .* p0) ./ k; end; (p1, N .* (x .* p1 .- p0) ./ (x .^ 2 .- 1)))
    for _ in 1:100; p, dp = leg(x); x .-= p ./ dp; end
    _, dp = leg(x); ((1 .- x) ./ 2, 1 ./ ((1 .- x .^ 2) .* dp .^ 2))
end
hdelta(Δ, s, K) = sum(GL_W[i] * exp(-K * GL_U[i] / 2) * 0.5 * (exp(-s^2 * (GL_U[i] - Δ)^2 / 2) + exp(-s^2 * (GL_U[i] + Δ)^2 / 2)) for i in eachindex(GL_U))
h0(s, K) = hdelta(0, s, K)
function sdelta(σ, α)
    d = size(σ, 1); D = displace_exact(2im * α, d); S = zeros(ComplexF64, 2d - 1)
    @inbounds for j in 1:d, k in 1:d; S[j-k+d] += D[k, j] * σ[j, k]; end
    S
end
function qcrb_gauss(σ, α, s, H)
    d = size(σ, 1); S = sdelta(σ, α)
    C = sum(S[i] * exp(-((i - d)^2) * s^2 / 2) for i in eachindex(S)); dC = 4im * α * sum(S[i] * H[i] for i in eachindex(S))
    v = 1 / qfi_from_C(C, dC); isnan(v) ? Inf : v
end
"min over α, quasi-static noise of rms s (rad per round) on top of the thermal channel (gc, gh); any S(r)|n⟩"
function gauss_min(n, s_sq, srms, gc, gh)
    r = rr(s_sq); σ = engine_state(n, r, 0.0, 0.0, gc, gh)[1]; d = size(σ, 1)
    K, _ = thermal_dictionary(gc, gh); H = [hdelta(Δ, srms, K) for Δ in -(d-1):(d-1)]
    al = collect(range(0.02, amax_r(r), length=50)); q = [qcrb_gauss(σ, a, srms, H) for a in al]; k = argmin(q)
    a, v = golden(x -> qcrb_gauss(σ, x, srms, H), al[max(k - 1, 1)], al[min(k + 1, end)]; it=35)
    min(v, q[k])
end
logi(xs, ys, x) = (x < xs[1] || x > xs[end] || !isfinite(x)) ? Inf :
    (k = min(searchsortedlast(xs, x), length(xs) - 1); exp(log(ys[k]) + (log(ys[k+1]) - log(ys[k])) * (log(x) - log(xs[k])) / (log(xs[k+1]) - log(xs[k]))))

# %% [markdown]
# ## 0. Validation of the new closed-form pieces (tolerance 5 × 10⁻⁵ where exact)
#
# * imperfect-preparation mixture (Eq. 6/14b with $\sum_k p_k L_k$) vs the engine (components summed), $b = 10^{-4}$;
# * the Gaussian-noise formula vs a dense Lindblad solution $e^{L + L_\delta}$ with a static detuning term, at fixed δ and
#   averaged over δ by 120-point Gauss–Hermite quadrature; its $s \to 0$ limit vs Eq. (6).

# %%
println("mixture closed form vs engine (b = 1e-4):")
for (n, F, r, gp, gc, gh) in ((2, 0.98, 0.0, 0.5, 0.1, 0.1), (3, 0.98, 0.0, 0.3, 0.4, 0.05), (1, 0.99, 0.5, 0.0, 0.2, 0.2), (5, 0.98, 0.0, 2.0, 0.3, 0.3))
    p = prep_weights(n, F); ρ, dρ = engine_mix(p, r, 1e-4, gp, gc, gh)
    check!("mix", @sprintf("n=%d F=%.2f r=%.1f (Γφt,Γct,Γht)=(%.1f,%.2f,%.2f)", n, F, r, gp, gc, gh), min_state(ρ, dρ, r)[1], min_mix(p, r, gp, gc, gh)[1])
end
println("\nGaussian quasi-static noise: closed form vs dense Lindblad exp(L + L_δ), d = 24:")
let d = 24
    nop = Diagonal(0.0:d-1); Id = Matrix(1.0I, d, d)
    function brute_delta(rho0, b, δ, gc, gh; h=1e-5)
        Ld = -im .* δ .* (kron(Id, nop) .- kron(transpose(nop), Id))
        ev(bb) = reshape(exp(liouvillian(d, bb, 0.0, gc, gh) .+ Ld) * vec(ComplexF64.(rho0)), d, d)
        ev(b), (ev(b + h) .- ev(b - h)) ./ (2h)
    end
    ghx, ghw = let N = 120; E = eigen(SymTridiagonal(zeros(N), [sqrt(k / 2) for k in 1:N-1])); (E.values, E.vectors[1, :] .^ 2); end
    for (nn, r, g, α, s) in ((1, 0.0, 0.1, 0.6, 0.7), (0, 0.4, 0.05, 0.9, 0.5), (2, 0.3, 0.0, 0.5, 1.2))
        ψ = squeezed_fock_frame(nn, r, d); rho0 = ψ * ψ'
        σ = brute_propagate(ComplexF64.(rho0), 0.0, 0.0, g, g)[1]; V = displace_exact(2im * α, d)
        δ = 0.8; ρ, dρ = brute_delta(rho0, 1e-5, δ, g, g)
        S = sdelta(σ, α); C = sum(S[i] * exp(-im * (i - d) * δ) for i in eachindex(S))
        reg = sum(GL_W[i] * cos(δ * GL_U[i]) for i in eachindex(GL_U))
        check!("gaus", @sprintf("fixed δ=%.1f, n=%d r=%.1f γt=%.2f α=%.1f", δ, nn, r, g, α), 1 / qfi_from_C(C, 4im * α * reg * C), 1 / qfi_from_C(tr(V * ρ), tr(V * dρ)))
        Cs = 0.0im; dCs = 0.0im
        for (x, w) in zip(ghx, ghw); ρ, dρ = brute_delta(rho0, 1e-5, sqrt(2) * s * x, g, g); Cs += w * tr(V * ρ); dCs += w * tr(V * dρ); end
        H = [hdelta(Δ, s, 0.0) for Δ in -(d-1):(d-1)]
        check!("gaus", @sprintf("average over δ~N(0,%.1f²), n=%d r=%.1f γt=%.2f α=%.1f", s, nn, r, g, α), qcrb_gauss(σ, α, s, H), 1 / qfi_from_C(Cs, dCs))
        H0 = [hdelta(Δ, 0.0, 0.0) for Δ in -(d-1):(d-1)]
        check!("gaus", @sprintf("s → 0 limit = Eq. (6), n=%d r=%.1f γt=%.2f α=%.1f", nn, r, g, α), qcrb_gauss(σ, α, 0.0, H0), qcrb_th(α, nn, r, g, g))
    end
end

# %% [markdown]
# ## Parameters

# %%
E5 = (T2=missing, gamma=missing, t_cool=missing, t_pi=missing, t_det=missing, nbar0=missing)   # fill in to add E5 everywhere
EXPS = [(id="E1", Gp=2 / 0.050, Gc=0.2, Gh=0.2, src="arXiv:2412.04865"),
        (id="E2", Gp=2 / 0.1019, Gc=27.0, Gh=27.0, src="arXiv:2203.13271 (single ion)"),
        (id="E3", Gp=2 / 0.00155, Gc=0.0, Gh=0.0, src="arXiv:2411.04765 (rocking mode)"),
        (id="E4", Gp=365.0, Gc=50.0, Gh=10.0, src="draft parameter set (1104 rates)")]
const E5_READY = all(!ismissing, values(E5))
E5_READY && push!(EXPS, (id="E5", Gp=2 / E5.T2, Gc=E5.gamma, Gh=E5.gamma, src="user"))
ΓL(e) = e.Gp + e.Gc - e.Gh
tnat(e) = XSTAR / ΓL(e)
const SCHED = [(tc, tp, td) for tc in (0.5e-3, 2e-3) for tp in (10e-6, 50e-6) for td in (0.3e-3, 1e-3)]
const REF_SCHED = (0.5e-3, 10e-6, 0.3e-3)
const FS = [1.0, 0.99, 0.98]
const TS = [0.010, 0.050, 0.200, 1.000]
sched_of(e) = e.id == "E5" ? [(E5.t_cool, E5.t_pi, E5.t_det)] : SCHED
nbth_of(e) = e.id == "E5" ? E5.nbar0 : 0.1
tdead(n, sc) = sc[1] + n * sc[2] + sc[3]

rows = Any[("E1", "gamma", 0.2, "1/s", "arXiv:2412.04865", "given"), ("E1", "T2", 0.050, "s", "arXiv:2412.04865", "given"),
           ("E2", "gamma", 27.0, "1/s", "arXiv:2203.13271", "given (single ion)"), ("E2", "T2", 0.1019, "s", "arXiv:2203.13271", "given (single ion)"),
           ("E3", "T2", 0.00155, "s", "arXiv:2411.04765", "given (rocking mode)"), ("E3", "gamma", 0.0, "1/s", "arXiv:2411.04765", "given (rocking mode)"),
           ("E4", "Gamma_phi", 365.0, "1/s", "draft parameter set", "given"), ("E4", "Gamma_c", 50.0, "1/s", "draft parameter set", "given"),
           ("E4", "Gamma_h", 10.0, "1/s", "draft parameter set", "given")]
for k in keys(E5); push!(rows, ("E5", string(k), ismissing(E5[k]) ? "" : E5[k], "", "placeholder (user)", "to be filled in")); end
for e in EXPS
    append!(rows, [(e.id, "Gamma_phi", e.Gp, "1/s", "derived", e.id == "E4" ? "given" : "2/T2"), (e.id, "Gamma_c", e.Gc, "1/s", "derived", e.id == "E4" ? "given" : "= gamma (hot bath)"),
                   (e.id, "Gamma_h", e.Gh, "1/s", "derived", e.id == "E4" ? "given" : "= gamma (hot bath)"), (e.id, "Gamma_L", ΓL(e), "1/s", "derived", "Gp + Gc - Gh"),
                   (e.id, "t_natural", tnat(e), "s", "derived", "x*/Gamma_L, x* = 2.513")])
end
append!(rows, [("scan", "t_cool", "0.5e-3;2e-3", "s", "task specification", "Q2"), ("scan", "t_pi", "10e-6;50e-6", "s", "task specification", "Q2"),
               ("scan", "t_det", "0.3e-3;1e-3", "s", "task specification", "Q2"), ("scan", "F", "1;0.99;0.98", "", "task specification", "eps_n = 1 - F^n"),
               ("scan", "nbar_admixture", 0.1, "", "task specification", "thermal admixture"), ("scan", "T", "0.01;0.05;0.2;1", "s", "task specification", "budgets")])
write_csv("experiments.csv", ["experiment", "parameter", "value", "unit", "source", "note"], rows)
@printf("\n%-4s %9s %7s %7s %9s %10s %9s %9s %9s\n", "", "Γφ [1/s]", "Γc", "Γh", "Γ_L", "t_nat [ms]", "Γφ t_nat", "Γc t_nat", "Γh t_nat")
for e in EXPS
    t = tnat(e); @printf("%-4s %9.2f %7.2f %7.2f %9.2f %10.4f %9.4f %9.4f %9.4f\n", e.id, e.Gp, e.Gc, e.Gh, ΓL(e), 1e3t, e.Gp * t, e.Gc * t, e.Gh * t)
end
E5_READY || println("E5: placeholders not filled in, skipped in every section")

# %% [markdown]
# ## Q1 — Which state at equal energy?
#
# Energy caps $\bar N \in \{1,2,5,10\}$ with $\langle n\rangle = n\cosh 2r + \sinh^2 r = n + (2n+1)\sinh^2 r$. Candidates: every
# $\hat S(r)|n\rangle$ with $\langle n\rangle \le \bar N$, $n \le 10$, $\sinh^2 r$ in quarters of the cap (this contains Fock $n=\bar N$ and
# squeezed vacuum $\sinh^2 r = \bar N$). Grid $\Gamma_\phi t \in [10^{-3}, 10]$ (plus $\Gamma_\phi = 0$) × $\gamma t \in [0, 1]$, hot bath $\Gamma_c = \Gamma_h = \gamma$.
#
# | region | $b\to0$ | $b = 0.3$ |
# |---|---|---|
# | $\Gamma_\phi = 0$ | Eq. (6), all states (exact, $b$-independent) | Eq. (6) |
# | $\gamma = 0$ | Eq. (14) Fock, Eq. (14c) series all states (exact) | engine, all Fock + squeezed candidates |
# | both | Eq. (14b) Fock (exact); engine $b=10^{-4}$ squeezed candidates | engine |
#
# Engine squeezed states where no closed form exists: for $\bar N \le 2$ every squeezed state. For $\bar N = 5, 10$ (cutoffs up
# to ≈ 500) a local search in $\sinh^2 r$ along the candidate list of each $n$, started from the best squeezed state of Eq. (14c)
# at the same $\Gamma_\phi t$ and the best of Eq. (6) at the same $\gamma t$ (at the smaller squeezing of the two, plus squeezed
# vacuum at that squeezing); it moves to a neighbour while the QCRB decreases. The $\bar N \le 2$ maps run both and test the search.

# %%
NBARS = QUICK ? [1, 2, 5] : [1, 2, 5, 10]
STATES = let S = Set{Tuple{Int,Float64}}()
    for N in NBARS, n in 0:min(N, 10), fr in (0.0, 0.25, 0.5, 0.75, 1.0)
        push!(S, (n, round(fr * (N - n) / (2n + 1), digits=10)))
    end
    sort(collect(S))
end
eligible(st, N) = energy(st...) <= N + 1e-9
GP1 = QUICK ? [0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0] : vcat(0.0, 10 .^ range(-3, 1, length=13))
GH1 = QUICK ? [0.0, 0.1, 1.0] : [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
FULLN = [1, 2]
println("$(length(STATES)) candidate states, grid $(length(GP1)) × $(length(GH1))")
V = Dict{Tuple{Symbol,Int,Float64,Float64,Float64},Tuple{Float64,String}}()   # (layer, n, s, gp, g) → (QCRB, method)
# Eq. (6) along Γφ = 0 (both layers: Eq. 6 does not depend on b)
for st in STATES, g in GH1
    q = min_qcrb_th(st[1], rr(st[2]), g, g)[1]
    V[(:weak, st..., 0.0, g)] = (q, "Eq6"); V[(:b03, st..., 0.0, g)] = (q, "Eq6")
end
# Eq. (14c) along γ = 0, all states
xs = GP1[2:end]
jobs = sort(STATES, by=st -> -energy(st...) - 3st[2])
t = @elapsed ser = tmap(st -> series_curve_state(st..., xs), jobs)
for (st, v) in zip(jobs, ser), (k, x) in enumerate(xs); V[(:weak, st..., x, 0.0)] = (v[k], "Eq14c"); end
@printf("Eq. (14c) series: %d states × %d values in %.0f s\n", length(jobs), length(xs), t)
println("Eq. (14c) at r = 0 vs Eq. (14) (Fock states, pure dephasing):")
for n in (0, 1, 5), x in xs[[1, cld(length(xs), 2), end]]
    (n, 0.0) in STATES && check!("14c", @sprintf("series Fock n=%d Γφt=%.3g vs Eq. 14", n, x), V[(:weak, n, 0.0, x, 0.0)][1], qcrb_weak(n, x))
end
# Eq. (14b) interior, Fock
for st in STATES, gp in xs, g in GH1[2:end]
    st[2] == 0 && (V[(:weak, st..., gp, g)] = (min_mix(fockp(st[1]), 0.0, gp, g, g)[1], "Eq14b"))
end

# %%
best_sq(layer, N, gp, g) = (c = [(V[(layer, st..., gp, g)][1], st) for st in STATES if st[2] > 0 && eligible(st, N) && haskey(V, (layer, st..., gp, g))]; isempty(c) ? nothing : minimum(c)[2])
slist(n, N) = sort([st[2] for st in STATES if st[1] == n && st[2] > 0 && eligible(st, N)])
"local search in sinh²r along each n's candidate list, from the given starts; valf(n, s) → QCRB"
function local_best(valf, N, starts)
    best = (Inf, (0, 0.0))
    for (n, s0) in starts
        L = slist(n, N); isempty(L) && continue
        k = argmin(abs.(L .- s0)); vk = valf(n, L[k])
        for dir in (-1, 1)
            while 1 <= k + dir <= length(L)
                vj = valf(n, L[k+dir]); vj < vk ? (k += dir; vk = vj) : break
            end
        end
        vk < best[1] && (best = (vk, (n, L[k])))
    end
    best
end
# starts: each single-noise optimum (c1: Eq. 14c at the same Γφt, c2: Eq. 6 at the same γt), lowered to the smaller
# squeezing of the two for the same n (adding the other noise only lowers the optimal squeezing), plus squeezed vacuum
function starts_for(N, c1, c2)
    cs = [c for c in (c1, c2) if c !== nothing]
    isempty(cs) && return [(0, Float64(N))]
    smin = minimum(c[2] for c in cs)
    st = [(c[1], minimum(d[2] for d in cs if d[1] == c[1])) for c in cs]
    any(c -> c[1] == 0, st) || push!(st, (0, smin))
    unique(st)
end
const ENGV = Dict{Tuple{Symbol,Int,Float64,Float64,Float64},Float64}(); const ENGL = ReentrantLock()
function engv(layer, n, s, gp, g)
    key = (layer, n, s, gp, g)
    v = lock(() -> get(ENGV, key, NaN), ENGL); isnan(v) || return v
    t0 = time(); v = eng_min(n, s, layer == :weak ? 1e-4 : 0.3, gp, g, g)[1]
    lock(ENGL) do
        ENGV[key] = v
        open(PROGRESS, "a") do io; @printf(io, "%s %5d  %s n=%d s=%.3g Γφt=%.3g γt=%.3g  %.1f s\n", Libc.strftime("%T", time()), length(ENGV), key[1], n, s, gp, g, time() - t0); end
    end
    v
end
const PROGRESS = joinpath(ROOT, ".runlogs", "q1227_progress.log"); isfile(PROGRESS) && rm(PROGRESS)
tasks = [(layer, N, gp, g) for layer in (:weak, :b03) for N in NBARS for gp in xs for g in GH1 if !(layer == :weak && g == 0)]
tasks = tasks[sortperm([-(t[2] * (t[1] == :b03 ? 1.1 : 1.0) + 0.1 * log10(t[3])) for t in tasks])]
println("Q1 engine tasks: $(length(tasks)) grid points × caps")
# Q1227_REUSE_Q1=1: prefill the engine cache from data/1227/q1_state_values.csv (written by this cell, full precision);
# the task loop below is unchanged and computes only values that are missing.
if get(ENV, "Q1227_REUSE_Q1", "0") == "1" && isfile(joinpath(DATA_DIR, "q1_state_values.csv"))
    for l in readlines(joinpath(DATA_DIR, "q1_state_values.csv"))[2:end]
        c = strip.(split(l, ','), '"'); startswith(c[8], "engine") || continue
        ENGV[(Symbol(c[1]), parse(Int, c[2]), parse(Float64, c[3]), parse(Float64, c[5]), parse(Float64, c[6]))] = parse(Float64, c[7])
    end
    println("reusing $(length(ENGV)) engine values from data/1227/q1_state_values.csv (file time $(Libc.strftime("%F %T", mtime(joinpath(DATA_DIR, "q1_state_values.csv")))))")
end
clear_ro!()
LOCAL = Dict()
t = @elapsed lres = tmap(tasks) do tk
    layer, N, gp, g = tk
    layer == :b03 && for n in 0:min(N, 10); engv(:b03, n, 0.0, gp, g); end
    N in FULLN && for st in STATES; (st[2] > 0 && eligible(st, N)) && engv(layer, st..., gp, g); end
    local_best((n, s) -> engv(layer, n, s, gp, g), N, starts_for(N, best_sq(:weak, N, gp, 0.0), best_sq(:weak, N, 0.0, g)))
end
for (tk, r) in zip(tasks, lres); LOCAL[tk] = r; end
for (k, v) in ENGV; V[k] = (v, k[1] == :weak ? "engine b=1e-4" : "engine b=0.3"); end
@printf("engine: %d values (%d computed in this run) in %.0f s\n", length(ENGV), isfile(PROGRESS) ? countlines(PROGRESS) : 0, t)
clear_ro!()
println("engine (b = 1e-4) vs Eq. (14b) for Fock states with heating + dephasing, and vs Eq. (6)/(14c) on the edges:")
for (n, gp, g) in ((0, 0.1, 0.1), (2, 1.0, 0.3), (5, 0.01, 1.0), (10, 3.0, 0.5))
    check!("14b", "engine Fock n=$n Γφt=$gp γt=$g vs Eq. 14b", eng_min(n, 0.0, 1e-4, gp, g, g)[1], min_mix(fockp(n), 0.0, gp, g, g)[1])
end
for (n, s, gp, g) in ((0, 1.0, 0.0, GH1[end-1]), (1, round(1 / 3, digits=10), 0.0, GH1[2]), (0, 2.0, xs[cld(length(xs), 2)], 0.0), (1, round(1 / 12, digits=10), xs[end-2], 0.0))
    haskey(V, (:weak, n, s, gp, g)) || (println("  (skipped: state not on grid)"); continue)
    lab = gp == 0 ? "Eq. 6" : "Eq. 14c"
    check!(gp == 0 ? "6" : "14c", @sprintf("engine S(r)|%d⟩ sinh²r=%.3g Γφt=%.3g γt=%.3g vs %s", n, s, gp, g, lab), eng_min(n, s, 1e-4, gp, g, g)[1], V[(:weak, n, s, gp, g)][1])
end
check!("6", "engine b=0.3, S(r)|0⟩ sinh²r=1, γt=$(GH1[end-1]), Γφ=0 vs Eq. 6", eng_min(0, 1.0, 0.3, 0.0, GH1[end-1], GH1[end-1])[1], V[(:weak, 0, 1.0, 0.0, GH1[end-1])][1])

# %%
function bestof(layer, N, gp, g; only=nothing)
    c = [(V[(layer, st..., gp, g)][1], st) for st in STATES if eligible(st, N) && haskey(V, (layer, st..., gp, g)) && (only === nothing || only(st))]
    minimum(c)
end
Q1ROWS = []; Q1MAP = Dict()
for layer in (:weak, :b03), N in NBARS, gp in GP1, g in GH1
    b = bestof(layer, N, gp, g); fk = bestof(layer, N, gp, g; only=st -> st[2] == 0)
    nev = count(st -> eligible(st, N) && haskey(V, (layer, st..., gp, g)), STATES)
    Q1MAP[(layer, N, gp, g)] = (q=b[1], st=b[2], qf=fk[1], nf=fk[2][1], gain=fk[1] / b[1])
    push!(Q1ROWS, (string(layer), N, gp, g, b[2][1], b[2][2], rr(b[2][2]), stype(b[2]...), b[1], fk[2][1], fk[1], fk[1] / b[1], nev, V[(layer, b[2]..., gp, g)][2]))
end
write_csv("q1_equal_energy_map.csv", ["layer", "Nbar", "Gphi_t", "gamma_t", "best_n", "best_sinh2r", "best_r", "best_type", "qcrb_best",
          "best_fock_n", "qcrb_best_fock", "gain_over_best_fock", "states_evaluated", "method_best"], Q1ROWS)
write_csv("q1_state_values.csv", ["layer", "n", "sinh2r", "energy", "Gphi_t", "gamma_t", "qcrb", "method"],
          [(string(k[1]), k[2], k[3], energy(k[2], k[3]), k[4], k[5], v...) for (k, v) in sort(collect(V), by=first)])
# local-search test: for N̄ ≤ 2 every squeezed state was run; did the local search find the best squeezed state?
let agree = 0, tot = 0, worst = 1.0
    for tk in tasks
        tk[2] in FULLN || continue
        full = bestof(tk[1], tk[2], tk[3], tk[4]; only=st -> st[2] > 0)
        tot += 1; agree += LOCAL[tk][2] == full[2]; worst = max(worst, LOCAL[tk][1] / full[1])
    end
    @printf("\nlocal-search test (N̄ ≤ 2, %d engine points): same best squeezed state at %d, worst QCRB ratio search/full = %.4f\n", tot, agree, worst)
    global SHORTCUT = (tot=tot, agree=agree, worst=worst)
end
for layer in (:weak, :b03)
    println("\nlayer $(layer == :weak ? "b → 0" : "b = 0.3"): best state type (gain over best Fock), rows γt, columns Γφt = ", join([@sprintf("%.3g", x) for x in GP1], " "))
    for N in NBARS
        println("  N̄ = $N")
        for g in GH1
            @printf("    γt=%-5.3g %s\n", g, join([(m = Q1MAP[(layer, N, gp, g)]; @sprintf("%s%-5.2f", Dict("vacuum" => "V", "Fock" => "F", "squeezed vacuum" => "S", "squeezed Fock" => "SF")[stype(m.st...)], m.gain)) for gp in GP1], " "))
        end
    end
end

# %% [markdown]
# ### Equal-energy crossover: where Fock $n=\bar N$ overtakes squeezed vacuum $\sinh^2 r = \bar N$
# At $\gamma = 0$ both sides are exact (Eq. 14 vs Eq. 14c), so the crossover is found by root finding. At $\gamma t > 0$
# it is interpolated on the grid (Eq. 14b vs engine). The crossover between the *best* Fock state and the *best* squeezed
# state of the cap is also given (grid interpolation).

# %%
series_one(n, s, x) = (r = rr(s); d = psi_d(n, r); ψ = squeezed_fock_frame(n, r, d); series_min_rho(ψ * ψ', r, x)[1])
function grid_cross(fa, fb, gps)
    v = [log(fa(gp) / fb(gp)) for gp in gps]
    for i in 1:length(v)-1
        (isfinite(v[i]) && isfinite(v[i+1]) && v[i] > 0 && v[i+1] <= 0) && return exp(log(gps[i]) + (log(gps[i+1]) - log(gps[i])) * v[i] / (v[i] - v[i+1]))
    end
    return NaN
end
CROSS = []
t = @elapsed for N in NBARS
    Δ(lx) = log(qcrb_weak(N, exp(lx)) / series_one(0, Float64(N), exp(lx)))
    v = [Δ(log(x)) for x in xs]; i = findfirst(k -> v[k] > 0 && v[k+1] <= 0, 1:length(v)-1)
    xc = i === nothing ? NaN : exp(brentq(Δ, log(xs[i]), log(xs[i+1])))
    row = Any[N, xc]
    for g in GH1[2:end]
        push!(row, grid_cross(gp -> V[(:weak, N, 0.0, gp, g)][1], gp -> V[(:weak, 0, Float64(N), gp, g)][1], xs))
    end
    for g in GH1
        push!(row, grid_cross(gp -> Q1MAP[(:weak, N, gp, g)].qf, gp -> bestof(:weak, N, gp, g; only=st -> st[2] > 0)[1], xs))
    end
    push!(CROSS, row)
end
@printf("crossovers in %.0f s\n", t)
hdr = vcat(["Nbar", "x_cross_FockN_vs_sqvacN_gamma0_exact"], ["x_cross_FockN_vs_sqvacN_gamma_t=$g" for g in GH1[2:end]], ["x_cross_bestFock_vs_bestSqueezed_gamma_t=$g" for g in GH1])
write_csv("q1_crossovers.csv", hdr, CROSS)
for r in CROSS
    @printf("N̄=%2d: Fock N̄ overtakes squeezed vacuum at Γφt = %.4g (γ=0, exact); γt>0: %s | best Fock vs best squeezed (γt = %s): %s\n", r[1], r[2],
            join([@sprintf("%.3g", x) for x in r[3:2+length(GH1)-1]], ", "), join(string.(GH1), "/"), join([@sprintf("%.3g", x) for x in r[2+length(GH1):end]], ", "))
end

# %% [markdown]
# ### The experiments at their natural round $t = x^*/\Gamma_L$
# Evaluated at each experiment's own rates (E4 has $\Gamma_c \ne \Gamma_h$). Fock: Eq. (14)/(14b) at $b\to0$; squeezed: Eq. (14c)
# for E3 (no heating), engine otherwise (candidates as above). $b = 0.3$: engine for everything.

# %%
Q1EXP = []
for e in EXPS
    tt = tnat(e); gp, gc, gh = e.Gp * tt, e.Gc * tt, e.Gh * tt
    for N in NBARS
        stt = starts_for(N, best_sq(:weak, N, xs[argmin(abs.(log.(xs) .- log(gp)))], 0.0), best_sq(:weak, N, 0.0, GH1[argmin(abs.(GH1 .- gh))]))
        allsq = [st for st in STATES if st[2] > 0 && eligible(st, N)]
        if gc == 0 && gh == 0
            sqv = tmap(st -> (series_one(st..., gp), st), allsq); sb0 = minimum(sqv)
        else
            sb0 = N in FULLN ? minimum(tmap(st -> (eng_min(st..., 1e-4, gp, gc, gh)[1], st), allsq)) : local_best((n, s) -> eng_min(n, s, 1e-4, gp, gc, gh)[1], N, stt)
        end
        fock = [(min_mix(fockp(n), 0.0, gp, gc, gh)[1], (n, 0.0)) for n in 0:N]
        b0 = minimum(vcat(fock, [sb0])); fb = minimum(fock)
        f3 = tmap(n -> (eng_min(n, 0.0, 0.3, gp, gc, gh)[1], (n, 0.0)), collect(0:N))
        sb3 = N in FULLN ? minimum(tmap(st -> (eng_min(st..., 0.3, gp, gc, gh)[1], st), allsq)) : local_best((n, s) -> eng_min(n, s, 0.3, gp, gc, gh)[1], N, stt)
        b3 = minimum(vcat(f3, [sb3])); fb3 = minimum(f3)
        push!(Q1EXP, (e.id, N, 1e3tt, gp, gc, gh, slabel(b0[2]...), stype(b0[2]...), b0[1], fb[1] / b0[1], slabel(b3[2]...), stype(b3[2]...), b3[1], fb3[1] / b3[1]))
        @printf("%s N̄=%2d t_nat=%.3f ms (Γφt %.3f, Γct %.3f, Γht %.3f): b→0 best %-26s gain %.3f | b=0.3 best %-26s gain %.3f\n", e.id, N, 1e3tt, gp, gc, gh,
                slabel(b0[2]...), fb[1] / b0[1], slabel(b3[2]...), fb3[1] / b3[1])
    end
end
write_csv("q1_experiments.csv", ["experiment", "Nbar", "t_nat_ms", "Gphi_t", "Gc_t", "Gh_t", "best_state_b0", "best_type_b0", "qcrb_b0", "gain_over_fock_b0",
          "best_state_b03", "best_type_b03", "qcrb_b03", "gain_over_fock_b03"], Q1EXP)
clear_ro!()

# %% [markdown]
# ## Q2 — Scheduling with a preparation cost
#
# $m$ rounds in a budget $T$, each with signal time $t = T/m - t_d(n)$ and dead time $t_d(n) = t_{cool} + n\,t_\pi + t_{det}$.
# The squeezing operation is taken to fit inside $t_{cool}$ (it adds no dead time). $\mathrm{Var}(M_{tot}) = T^2 q(t)/(m t^2)$ with
# $M_{tot} = \kappa T$ and $q$ the single-round bound at $b \to 0$:
#
# * Fock $n \le 10$ with preparation infidelity: the mixture closed form (exact for every experiment);
# * $\hat S(r)|n\rangle$, $n \le 3$, $r \in \{0.25, 0.5, 0.75, 1\}$, with $\hat S$ applied after the imperfect Fock preparation:
#   E3 Eq. (14c) (exact); E1, E2, E4 the engine ($b = 10^{-4}$, components summed), for $(\Gamma_\phi + \Gamma_c + \Gamma_h)t \le 8$.
#
# $q(t)$ is tabulated on a log grid in $t$ and interpolated to locate the optimum; the optimum is then re-evaluated exactly.

# %%
const RS2 = [0.25, 0.5, 0.75, 1.0]
TG = 10 .^ range(log10(10e-6), log10(1.0), length=QUICK ? 61 : 241)
tcap(e) = 8 / (e.Gp + e.Gc + e.Gh)
QF = Dict()
t = @elapsed begin
    jobsF = [(e, n, F) for e in EXPS for n in 0:10 for F in FS]
    resF = tmap(j -> [min_mix(prep_weights(j[2], j[3]; nb=nbth_of(j[1])), 0.0, j[1].Gp * tt, j[1].Gc * tt, j[1].Gh * tt)[1] for tt in TG], jobsF)
    for (j, v) in zip(jobsF, resF); QF[(j[1].id, j[2], j[3])] = v; end
end
@printf("Fock tables: %d × %d t values in %.0f s\n", length(jobsF), length(TG), t)

# squeezed: components S(r)|k⟩, k ≤ 6 (thermal admixture truncated at k = 6, weight < 1e-8)
const KTH = 6
AGS(r) = collect(range(0.02, amax_r(r), length=120))
TGS = Dict(e.id => 10 .^ range(log10(10e-6), log10(e.Gc + e.Gh == 0 ? 1.0 : tcap(e)), length=QUICK ? 9 : (e.Gc + e.Gh == 0 ? 61 : 31)) for e in EXPS)
COMP = Dict()
clear_ro!()
t = @elapsed begin
    cj = [(e, k, r, it) for e in EXPS if e.Gc + e.Gh > 0 for k in 0:KTH for r in RS2 for it in eachindex(TGS[e.id])]
    cj = cj[sortperm([-(j[3] * 10 + j[2] + j[4] / 5) for j in cj])]
    cres = tmap(cj) do j
        e, k, r, it = j; tt = TGS[e.id][it]
        ρ, dρ = engine_state(k, r, 1e-4, e.Gp * tt, e.Gc * tt, e.Gh * tt)
        Vs = PaperLib.readouts_frame(size(ρ, 1), AGS(r), :engine)
        ([trprod(Vm, ρ) for Vm in Vs], [trprod(Vm, dρ) for Vm in Vs])
    end
    for (j, c) in zip(cj, cres); COMP[(j[1].id, j[2], j[3], j[4])] = c; end
end
@printf("squeezed components (engine): %d runs in %.0f s\n", length(cj), t)
clear_ro!()
function parab_min(q, al)
    k = argmin(q); (k == 1 || k == length(q) || !isfinite(q[k-1]) || !isfinite(q[k+1])) && return q[k]
    y1, y2, y3 = q[k-1], q[k], q[k+1]; den = y1 - 2y2 + y3
    den <= 0 ? y2 : y2 - (y1 - y3)^2 / (8den)
end
function q_sq_engine(eid, n, r, F, it; nb=0.1)
    w = prep_weights(n, F; nb=nb, kmax=KTH)
    C = sum(w[k+1] .* COMP[(eid, k, r, it)][1] for k in 0:KTH if w[k+1] > 0)
    dC = sum(w[k+1] .* COMP[(eid, k, r, it)][2] for k in 0:KTH if w[k+1] > 0)
    q = [1 / qfi_from_C(C[i], dC[i]) for i in eachindex(C)]; q[isnan.(q)] .= Inf
    parab_min(q, AGS(r))
end
function series_mix(n, r, F, x; nb=0.1)
    w = prep_weights(n, F; nb=nb, kmax=KTH); d = psi_d(KTH, r)
    rho0 = sum(w[k+1] .* (ψ = squeezed_fock_frame(k, r, d); ψ * ψ') for k in 0:KTH if w[k+1] > 0)
    series_min_rho(rho0, r, x)[1]
end
QS = Dict()
t = @elapsed begin
    sj = [(e, n, r, F) for e in EXPS for n in 0:3 for r in RS2 for F in FS]
    sres = tmap(sj) do j
        e, n, r, F = j
        e.Gc + e.Gh == 0 ? [series_mix(n, r, F, e.Gp * tt; nb=nbth_of(e)) for tt in TGS[e.id]] : [q_sq_engine(e.id, n, r, F, it; nb=nbth_of(e)) for it in eachindex(TGS[e.id])]
    end
    for (j, v) in zip(sj, sres); QS[(j[1].id, j[2], j[3], j[4])] = v; end
end
@printf("squeezed tables: %d in %.0f s\n", length(sj), t)
# at the cap, is squeezing already useless?
for e in EXPS
    e.Gc + e.Gh == 0 && continue
    k = length(TGS[e.id]); fb = minimum(logi(TG, QF[(e.id, n, 1.0)], TGS[e.id][k]) for n in 0:10); sb = minimum(QS[(e.id, n, r, 1.0)][k] for n in 0:3 for r in RS2)
    @printf("%s: at the squeezed-state cap t = %.3g ms, best squeezed / best Fock = %.3f (> 1: squeezing already loses)\n", e.id, 1e3 * TGS[e.id][k], sb / fb)
end

# %%
Q2STATES = vcat([(n, 0.0) for n in 0:10], [(n, r) for n in 0:3 for r in RS2])      # (n, r)
qtab(e, st, F, tt) = st[2] == 0 ? logi(TG, QF[(e.id, st[1], F)], tt) : logi(TGS[e.id], QS[(e.id, st[1], st[2], F)], tt)
function plan(e, sc, F, T; states=Q2STATES, q=qtab)
    best = (Inf, (0, 0.0), 0, 0.0); best1 = (Inf, (0, 0.0))
    for st in states
        td = tdead(st[1], sc); mmax = floor(Int, T / td * (1 - 1e-12))
        for m in 1:mmax
            tt = T / m - td; tt < TG[1] && break
            v = T^2 * q(e, st, F, tt) / (m * tt^2)
            v < best[1] && (best = (v, st, m, tt))
            m == 1 && v < best1[1] && (best1 = (v, st))
        end
    end
    best, best1
end
exact_q(e, st, F, tt) = st[2] == 0 ? min_mix(prep_weights(st[1], F; nb=nbth_of(e)), 0.0, e.Gp * tt, e.Gc * tt, e.Gh * tt)[1] :
    (e.Gc + e.Gh == 0 ? series_mix(st[1], st[2], F, e.Gp * tt; nb=nbth_of(e)) :
     (p = prep_weights(st[1], F; nb=nbth_of(e), kmax=KTH); (ρ, dρ) = engine_mix(p, st[2], 1e-4, e.Gp * tt, e.Gc * tt, e.Gh * tt); min_state(ρ, dρ, st[2])[1]))
pj = [(e, sc, F, T) for e in EXPS for sc in sched_of(e) for F in FS for T in TS]
t = @elapsed pres = tmap(j -> plan(j...), pj)
@printf("%d schedule optimisations in %.0f s\n", length(pj), t)
# exact re-evaluation at the optimum; for a Fock optimum m is also re-optimised exactly over m* ± 3
function refine(k)
    e, sc, F, T = pj[k]; b, b1 = pres[k]; isfinite(b[1]) || return (b, NaN, NaN)
    st1 = b1[2]; t1 = T - tdead(st1[1], sc); v1 = exact_q(e, st1, F, t1) * T^2 / t1^2      # one exposure, exact
    st = b[2]; td = tdead(st[1], sc)
    st[2] != 0 && return (b, exact_q(e, st, F, b[4]) * T^2 / (b[3] * b[4]^2), v1)
    c = [(exact_q(e, st, F, T / m - td) * T^2 / (m * (T / m - td)^2), m) for m in max(1, b[3] - 3):b[3]+3 if T / m - td > TG[1]]
    v, m = minimum(c); ((b[1], st, m, T / m - td), v, v1)
end
rf = tmap(refine, collect(eachindex(pj)))
pres = [((rf[k][1]), pres[k][2]) for k in eachindex(pj)]; ex = [r[2] for r in rf]; ex1 = [r[3] for r in rf]
Q2ROWS = []; Q2D = Dict()
for (k, (e, sc, F, T)) in enumerate(pj)
    b, b1 = pres[k]; st = b[2]
    Y = ΓL(e) * T; dd = ΓL(e) * tdead(0, sc)
    m12 = (ms = unique(max.(1, [1, floor(Int, Y / (ystar_dead(dd) + dd)), ceil(Int, Y / (ystar_dead(dd) + dd))])); ms[argmin([var_dead(m, Y, dd) for m in ms])])
    v12 = var_dead(m12, Y, dd) * Q0(0)
    vac = plan(e, sc, F, T; states=[(0, 0.0)])[1]
    Q2D[(e.id, sc, F, T)] = (st=st, m=b[3], t=b[4], var=b[1], var_exact=ex[k], var1=ex1[k], st1=b1[2], gain=ex1[k] / ex[k], m12=m12, v12=v12, mvac=vac[3], vvac=vac[1])
    push!(Q2ROWS, (e.id, 1e3sc[1], 1e6sc[2], 1e3sc[3], F, 1e3T, st[1], st[2], stype(st[1], st[2] == 0 ? 0.0 : sinh(st[2])^2), b[3], 1e3b[4], 1e3tdead(st[1], sc), b[1], ex[k], ex[k] / b[1] - 1,
                   b1[2][1], b1[2][2], ex1[k], ex1[k] / ex[k], vac[3], vac[1], m12, v12))
end
write_csv("q2_schedule.csv", ["experiment", "t_cool_ms", "t_pi_us", "t_det_ms", "F", "T_ms", "n", "r", "type", "m_opt", "t_sig_ms", "t_dead_ms", "Var_M_interp", "Var_M_exact",
          "interp_rel_err", "n_one_exposure", "r_one_exposure", "Var_one_exposure", "gain_vs_one_exposure", "m_opt_vacuum", "Var_vacuum", "m_eq12", "Var_eq12"], Q2ROWS)
println("max |interpolated/exact − 1| at the optima: ", @sprintf("%.1e", maximum(abs(r[15]) for r in Q2ROWS if isfinite(r[15]))))
println("\nreference schedule (t_cool, t_π, t_det) = (0.5 ms, 10 μs, 0.3 ms):")
@printf("%-4s %5s %7s | %-24s %5s %9s %12s %8s | %6s %12s\n", "", "F", "T [ms]", "best (n, r)", "m", "t [ms]", "Var(M_tot)", "gain", "m Eq12", "Var Eq12")
for e in EXPS, F in FS, T in TS
    haskey(Q2D, (e.id, REF_SCHED, F, T)) || continue
    q = Q2D[(e.id, REF_SCHED, F, T)]
    @printf("%-4s %5.2f %7.0f | %-24s %5d %9.4f %12.5g %8.3f | %6d %12.5g\n", e.id, F, 1e3T, q.st[2] == 0 ? "|$(q.st[1])⟩" : "S($(q.st[2]))|$(q.st[1])⟩", q.m, 1e3q.t, q.var_exact, q.gain, q.m12, q.v12)
end
println("\nbest state across the 8 schedules (F = 0.99): experiment, T → set of (n, r, m)")
for e in EXPS, T in TS
    s = unique([(Q2D[(e.id, sc, 0.99, T)].st, Q2D[(e.id, sc, 0.99, T)].m) for sc in sched_of(e)])
    println("  $(e.id) T=$(Int(1e3T)) ms: ", join(["(n=$(x[1][1]), r=$(x[1][2]), m=$(x[2]))" for x in s], " "))
end
println("\nEq. (12) check: E3 vacuum (pure dephasing, F irrelevant for n = 0), exact Var at the integer optimum vs var_dead × QCRB₀:")
for sc in SCHED[[1, end]], T in TS
    e = EXPS[3]; q = Q2D[(e.id, sc, 1.0, T)]; Y = ΓL(e) * T; dd = ΓL(e) * tdead(0, sc)
    tt = T / q.m12 - tdead(0, sc)
    check!("12", @sprintf("E3 vacuum, t_d=%.2f ms, T=%d ms: m_vac=%d, m_Eq12=%d", 1e3tdead(0, sc), Int(1e3T), q.mvac, q.m12), exact_q(e, (0, 0.0), 1.0, tt) * T^2 / (q.m12 * tt^2), q.v12)
end

# %% [markdown]
# ### Engine checks at finite total signal $M = 0.1, 0.3$
# Reference schedule, $F = 1$, the closed-form optimal state. Per-round signal $b = M t/T$; $m$ scanned over $m^* \pm 3$ and $m = 1$.

# %%
ECH = []
ej = [(e, T, M) for e in EXPS for T in (QUICK ? TS[1:2] : TS) for M in (0.1, 0.3) if haskey(Q2D, (e.id, REF_SCHED, 1.0, T))]
eres2 = tmap(ej) do j
    e, T, M = j; q = Q2D[(e.id, REF_SCHED, 1.0, T)]; st = q.st; s = st[2] == 0 ? 0.0 : sinh(st[2])^2
    td = tdead(st[1], REF_SCHED); ms = unique(vcat(1, [m for m in q.m-3:q.m+3 if m >= 1 && T / m - td > TG[1]]))
    out = Tuple{Int,Float64,Float64}[]
    for m in ms
        tt = T / m - td; qc = exact_q(e, st, 1.0, tt)
        # rounds with total noise > 50 per round (one exposure of long budgets) need > 1500 Strang steps; there the
        # closed form stands in (marked by engine == closed)
        qe = (e.Gp + e.Gc + e.Gh) * tt > 50 ? qc : eng_min(st[1], s, M * tt / T, e.Gp * tt, e.Gc * tt, e.Gh * tt)[1]
        push!(out, (m, T^2 * qe / (m * tt^2), T^2 * qc / (m * tt^2)))
    end
    out
end
for (j, out) in zip(ej, eres2)
    e, T, M = j; q = Q2D[(e.id, REF_SCHED, 1.0, T)]
    k = argmin([o[2] for o in out]); kc = findfirst(o -> o[1] == q.m, out); k1 = findfirst(o -> o[1] == 1, out)
    push!(ECH, (e.id, 1e3T, M, q.st[1], q.st[2], q.m, out[k][1], out[kc][2] / out[kc][3] - 1, out[k1][2] / out[k][2], q.gain))
    @printf("%s T=%5.0f ms M=%.1f: closed m*=%d, engine m*=%d, engine/closed − 1 at m* = %+.2e, gain engine %.3f vs closed %.3f\n", e.id, 1e3T, M, q.m, out[k][1], out[kc][2] / out[kc][3] - 1, out[k1][2] / out[k][2], q.gain)
end
write_csv("q2_engine_checks.csv", ["experiment", "T_ms", "M", "n", "r", "m_opt_closed", "m_opt_engine", "engine_over_closed_minus_1_at_m_opt", "gain_engine", "gain_closed"], ECH)
clear_ro!()

# %% [markdown]
# ## Q3 — When do the closed forms hold?
# Natural round of each experiment; Fock $n = 0, 1, 3, 5$; closed form Eq. (14)/(14b) ($b\to0$) vs the engine at per-round signal $M = b$.
# The thresholds $M_{1\%}$, $M_{10\%}$ are the first $b$ where $|\mathrm{engine}/\mathrm{closed} - 1|$ reaches 1 % and 10 %.
# Eq. (15) needs $X \gg 4b^2(n+1)$ with $X = \Gamma_\phi t$; "met" means $X/[4b^2(n+1)] \ge 10$. Eq. (15) has no heating, so its
# deviation from the engine is listed for reference only where $\gamma > 0$.

# %%
BG = 10 .^ range(-2, log10(3), length=QUICK ? 9 : 25)
q15(n, X, b) = 1 / maximum(qfi_strong(a, n, X, b) for a in 0.02:0.002:4.5)
Q3ROWS = []; Q3CURVES = []
q3j = [(e, n) for e in EXPS for n in (0, 1, 3, 5)]
q3res = tmap(q3j) do j
    e, n = j; tt = tnat(e); gp, gc, gh = e.Gp * tt, e.Gc * tt, e.Gh * tt
    qc = min_mix(fockp(n), 0.0, gp, gc, gh)[1]
    relf(b) = eng_min(n, 0.0, b, gp, gc, gh)[1] / qc - 1
    rels = [relf(b) for b in BG]
    th = Float64[]
    for thr in (0.01, 0.10)
        i = findfirst(k -> abs(rels[k]) < thr && abs(rels[k+1]) >= thr, 1:length(BG)-1)
        push!(th, i === nothing ? NaN : exp(brentq(lb -> abs(relf(exp(lb))) - thr, log(BG[i]), log(BG[i+1]))))
    end
    (qc, rels, th, gp)
end
for ((e, n), (qc, rels, th, X)) in zip(q3j, q3res)
    for (b, rl) in zip(BG, rels); push!(Q3CURVES, (e.id, n, b, rl)); end
    rat = [X / (4b^2 * (n + 1)) for b in th]
    e15 = [isnan(b) ? NaN : (tt = tnat(e); q15(n, X, b) / eng_min(n, 0.0, b, X, e.Gc * tt, e.Gh * tt)[1] - 1) for b in th]
    push!(Q3ROWS, (e.id, n, X, th[1], th[2], rat[1], rat[2], rat[1] >= 10 ? "yes" : "no", rat[2] >= 10 ? "yes" : "no", e15[1], e15[2]))
    @printf("%s n=%d (X = Γφt = %.3f): M_1%% = %.4g, M_10%% = %.4g; X/[4b²(n+1)] = %.3g / %.3g (Eq. 15 condition %s / %s); Eq.15/engine − 1 = %+.3f / %+.3f\n",
            e.id, n, X, th[1], th[2], rat[1], rat[2], rat[1] >= 10 ? "met" : "not met", rat[2] >= 10 ? "met" : "not met", e15[1], e15[2])
end
write_csv("q3_validity.csv", ["experiment", "n", "X_Gphi_t", "M_1pct", "M_10pct", "eq15_ratio_at_M1", "eq15_ratio_at_M10", "eq15_condition_met_M1", "eq15_condition_met_M10",
          "eq15_over_engine_minus_1_at_M1", "eq15_over_engine_minus_1_at_M10"], Q3ROWS)
write_csv("q3_validity_curves.csv", ["experiment", "n", "b", "engine_over_closed_minus_1"], Q3CURVES)
clear_ro!()

# %% [markdown]
# ### Robustness: quasi-static Gaussian frequency noise (E1, E2)
# Same $T_2$ read as the 1/e time of the motional coherence: Markovian $\Gamma_\phi = 2/T_2$ (coherence $e^{-t/T_2}$) vs a static
# Gaussian offset with $\sigma = \sqrt2/T_2$ (coherence $e^{-(t/T_2)^2}$), heating unchanged. $b \to 0$, $F = 1$, the Q2 state set.

# %%
GEXP = [e for e in EXPS if e.id in ("E1", "E2")]
TGG = Dict(e.id => 10 .^ range(-3, log10(tcap(e)), length=QUICK ? 6 : 19) for e in GEXP)
gj = [(e, st, it) for e in GEXP for st in Q2STATES if st[2] > 0 for it in eachindex(TGG[e.id])]
t = @elapsed gres = tmap(gj) do j
    e, st, it = j; tt = TGG[e.id][it]
    gauss_min(st[1], sinh(st[2])^2, sqrt(2) / (2 / e.Gp) * tt, e.Gc * tt, e.Gh * tt)
end
QG = Dict((j[1].id, j[2], j[3]) => v for (j, v) in zip(gj, gres))
@printf("Gaussian-noise squeezed states: %d in %.0f s\n", length(gj), t)
clear_ro!()
T2of(e) = 2 / e.Gp
function qG_fock(e, n, F, tt)
    K = thermal_dictionary(e.Gc * tt, e.Gh * tt)[1]
    min_mix(prep_weights(n, F), 0.0, 0.0, e.Gc * tt, e.Gh * tt)[1] * (f(K) / h0(sqrt(2) / T2of(e) * tt, K))^2
end
check!("gaus", "Fock h₀ shortcut = full Gaussian formula, E1 n=2, t=20 ms", qG_fock(EXPS[1], 2, 1.0, 0.02), gauss_min(2, 0.0, sqrt(2) / T2of(EXPS[1]) * 0.02, EXPS[1].Gc * 0.02, EXPS[1].Gh * 0.02))
GROWS = []
for e in GEXP, (it, tt) in enumerate(TGG[e.id])
    mk = [(min_mix(fockp(n), 0.0, e.Gp * tt, e.Gc * tt, e.Gh * tt)[1], (n, 0.0)) for n in 0:10]
    ms = [(logi(TGS[e.id], QS[(e.id, st[1], st[2], 1.0)], tt), st) for st in Q2STATES if st[2] > 0]
    gk = [(qG_fock(e, n, 1.0, tt), (n, 0.0)) for n in 0:10]; gs = [(QG[(e.id, st, it)], st) for st in Q2STATES if st[2] > 0]
    bm = minimum(vcat(mk, ms)); bg = minimum(vcat(gk, gs))
    push!(GROWS, (e.id, 1e3tt, tt / T2of(e), bm[2][1], bm[2][2], bm[1], mk[1][1] / bm[1], bg[2][1], bg[2][2], bg[1], gk[1][1] / bg[1], bm[2] == bg[2] ? "same" : "differs"))
end
write_csv("q3_gaussian_state_choice.csv", ["experiment", "t_ms", "t_over_T2", "markov_n", "markov_r", "markov_qcrb", "markov_gain_vs_vacuum", "gauss_n", "gauss_r",
          "gauss_qcrb", "gauss_gain_vs_vacuum", "state_choice"], GROWS)
for e in GEXP
    sel = [g for g in GROWS if g[1] == e.id]
    println("$(e.id): best state vs round length, Markov | Gaussian (gain over vacuum):")
    for g in sel[1:max(1, length(sel) ÷ 6):end]
        @printf("   t = %7.3f ms (t/T2 = %.3f): Markov (n=%d, r=%.2f) %.3f | Gauss (n=%d, r=%.2f) %.3f  %s\n", g[2], g[3], g[4], g[5], g[7], g[8], g[9], g[11], g[12])
    end
    dif = [g for g in sel if g[12] == "differs"]
    println("   choice differs at $(length(dif)) / $(length(sel)) round lengths", isempty(dif) ? "" : @sprintf(" (t from %.3g to %.3g ms)", dif[1][2], dif[end][2]))
end
# schedule under Gaussian noise (reference schedule): Fock exact over the full range, squeezed up to the cap
qtabG(e, st, F, tt) = st[2] == 0 ? qG_fock(e, st[1], F, tt) : ((F == 1.0 || st[1] == 0) ? logi(TGG[e.id], [QG[(e.id, st, it)] for it in eachindex(TGG[e.id])], tt) : Inf)
G2ROWS = []
for e in GEXP, F in (1.0, 0.99), T in TS
    bM = Q2D[(e.id, REF_SCHED, F, T)]
    bG, bG1 = plan(e, REF_SCHED, F, T; q=qtabG)
    push!(G2ROWS, (e.id, F, 1e3T, bM.st[1], bM.st[2], bM.m, 1e3bM.t, bM.gain, bG[2][1], bG[2][2], bG[3], 1e3bG[4], bG1[1] / bG[1], (bM.st, bM.m) == (bG[2], bG[3]) ? "same" : "changes"))
    @printf("%s F=%.2f T=%5.0f ms: Markov (n=%d, r=%.2f, m=%d, t=%.2f ms, gain %.3f) | Gaussian (n=%d, r=%.2f, m=%d, t=%.2f ms, gain %.3f)\n", e.id, F, 1e3T,
            bM.st..., bM.m, 1e3bM.t, bM.gain, bG[2]..., bG[3], 1e3bG[4], bG1[1] / bG[1])
end
write_csv("q3_gaussian_schedule.csv", ["experiment", "F", "T_ms", "markov_n", "markov_r", "markov_m", "markov_t_ms", "markov_gain", "gauss_n", "gauss_r", "gauss_m", "gauss_t_ms",
          "gauss_gain", "plan"], G2ROWS)

# %% [markdown]
# ## Experiment table

# %%
TAB = []
for e in EXPS, T in TS
    q = Q2D[(e.id, REF_SCHED, 0.99, T)]; st = q.st
    v3 = [r for r in Q3ROWS if r[1] == e.id]; n3 = argmin(abs.([r[2] for r in v3] .- st[1]))
    valid = st[2] == 0 ? (e.Gc + e.Gh == 0 ? "Eq. 14 (exact, b→0)" : "Eq. 14b (exact, b→0)") : (e.Gc + e.Gh == 0 ? "Eq. 14c (exact, b→0)" : "none (engine)")
    push!(TAB, (e.id, 1e3T, st[2] == 0 ? "Fock |$(st[1])⟩" : "S(r=$(st[2]))|$(st[1])⟩", 1e3q.t, q.m, q.gain, valid, v3[n3][2], v3[n3][4], v3[n3][5]))
end
write_csv("experiment_table.csv", ["experiment", "T_ms", "best_state", "t_sig_star_ms", "m_opt", "gain_vs_one_exposure", "valid_closed_form", "n_for_threshold", "M_1pct", "M_10pct"], TAB)
for r in TAB; @printf("%-3s T=%5.0f ms  %-18s t*=%8.4f ms  m=%4d  gain %7.3f  %-22s  M_1%%(n=%d)=%.3g\n", r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]); end

# %% [markdown]
# ## Figures

# %%
function catmap!(ax, layer, N; label=true)
    yy = GH1; xx = GP1[2:end]
    lx = log10.(xx); ex = vcat(lx[1] - (lx[2] - lx[1]) / 2, (lx[1:end-1] .+ lx[2:end]) ./ 2, lx[end] + (lx[end] - lx[end-1]) / 2)
    ey = collect(0:length(yy))
    Z = [findfirst(==(stype(Q1MAP[(layer, N, gp, g)].st...)), TYPES) - 1 for g in yy, gp in xx]
    cm = mcolors.ListedColormap([TYPECOL[t] for t in TYPES])
    ax.pcolormesh(10 .^ ex, ey, Z, cmap=cm, vmin=-0.5, vmax=3.5, alpha=0.55, shading="flat", edgecolors="white", linewidth=0.3)
    for (i, g) in enumerate(yy), (j, gp) in enumerate(xx)
        gn = Q1MAP[(layer, N, gp, g)].gain
        gn >= 1.005 && ax.text(gp, i - 0.5, @sprintf("%.2g", gn), ha="center", va="center", fontsize=4.6)
    end
    ax.set_xscale("log"); ax.set_yticks((1:length(yy)) .- 0.5); ax.set_yticklabels([@sprintf("%g", g) for g in yy])
    ax.set_xlabel(L"dephasing per round $\Gamma_\phi t$"); ax.set_ylabel(L"heating per round $\gamma t$"); ax.grid(false)
end
yrow(g) = (k = searchsortedlast(GH1, g); k >= length(GH1) ? length(GH1) - 0.5 : (k - 0.5) + (g - GH1[k]) / (GH1[k+1] - GH1[k]))
const mcolors = PyPlot.matplotlib.colors
const EMK = Dict("E1" => "o", "E2" => "s", "E3" => "^", "E4" => "D", "E5" => "P")
let
    fig, ax = subplots(1, 2, figsize=(W2[1], 2.9))
    Nm = 2; catmap!(ax[1], :weak, Nm)
    for e in EXPS
        tt = tnat(e); gp = e.Gp * tt; g = e.Gh * tt
        y = g > GH1[end] ? length(GH1) - 0.15 : yrow(g)
        ax[1].plot(gp, y, EMK[e.id], color="k", mfc="white", ms=5, mew=1.0, zorder=5)
        lbl = g > GH1[end] ? "$(e.id) (γt=$(round(g, digits=1)))" : e.id
        ax[1].annotate(lbl, (gp, y), xytext=(4, 3), textcoords="offset points", fontsize=6.2)
    end
    hs = [PyPlot.matplotlib.patches.Patch(color=TYPECOL[t], alpha=0.55, label=t) for t in TYPES]
    ax[1].legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=5.8, title="best state at \$\\bar N = $Nm\$, \$b\\to0\$ (numbers: gain over best Fock)", title_fontsize=6.0, borderaxespad=0.2)
    # (b) optimal rounds from Eq. (12): m_opt(Y, d)
    Ys = 10 .^ range(-1, 3.5, length=220); Ds = 10 .^ range(-2.3, 0.7, length=160)
    mopt(Y, d) = (ms = unique(max.(1, [1, floor(Int, Y / (ystar_dead(d) + d)), ceil(Int, Y / (ystar_dead(d) + d))])); ms[argmin([var_dead(m, Y, d) for m in ms])])
    Mz = [log10(mopt(Y, d)) for d in Ds, Y in Ys]
    pc = ax[2].pcolormesh(Ys, Ds, Mz, cmap="Greys", vmin=0, vmax=3.6, shading="auto", alpha=0.85)
    cs = ax[2].contour(Ys, Ds, Mz, levels=log10.([1.5, 10, 100, 1000]), colors="k", linewidths=0.5)
    ax[2].clabel(cs, fmt=Dict(zip(cs.levels, ["m=2", "10", "100", "1000"])), fontsize=5.5)
    for (k, e) in enumerate(EXPS)
        dd = ΓL(e) * tdead(0, REF_SCHED); yv = [ΓL(e) * T for T in TS]
        ax[2].plot(yv, fill(dd, length(yv)), EMK[e.id] * "-", color=COLORS[k], mfc="white", ms=4.5, lw=0.9, label=e.id)
        for (T, y) in zip(TS, yv); ax[2].annotate(string(Q2D[(e.id, REF_SCHED, 1.0, T)].m), (y, dd), xytext=(0, 5), textcoords="offset points", fontsize=5.3, ha="center", color=COLORS[k], bbox=Dict("boxstyle" => "round,pad=0.1", "fc" => "white", "ec" => "none", "alpha" => 0.8)); end
    end
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].grid(false)
    ax[2].set_xlabel(L"budget $Y=\Gamma_L T$"); ax[2].set_ylabel(L"dead time $d=\Gamma_L t_d$")
    ax[2].set_xlim(0.1, 6e3)
    ax[2].legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=4, fontsize=5.8, title="reference schedule; numbers: best \$m\$; grey: Eq. (12) \$m_{opt}\$", title_fontsize=6.0, borderaxespad=0.2)
    panel_labels!(ax; x=-0.2, y=1.13); fig.tight_layout(); save_paper(fig, "new_experiment_map")
end

# %%
let
    fig, ax = subplots(1, 2, figsize=W2)
    for (k, N) in enumerate(NBARS)
        ax[1].loglog(xs, [V[(:weak, N, 0.0, x, 0.0)][1] for x in xs], "-", color=COLORS[k], label="\$\\bar N=$N\$")
        ax[1].loglog(xs, [V[(:weak, 0, Float64(N), x, 0.0)][1] for x in xs], "--", color=COLORS[k])
        xc = CROSS[k][2]; isfinite(xc) && ax[1].plot(xc, qcrb_weak(N, xc), "o", color=COLORS[k], mfc="white", ms=4)
        ax[2].semilogx(xs, [Q1MAP[(:weak, N, x, 0.0)].gain for x in xs], "-", color=COLORS[k], label="\$\\bar N=$N\$, \$\\gamma t=0\$")
        g2 = 0.1 in GH1 ? 0.1 : GH1[2]
        ax[2].semilogx(xs, [Q1MAP[(:weak, N, x, g2)].gain for x in xs], "o--", color=COLORS[k], ms=2.5, lw=0.9)
    end
    ax[1].plot([], [], "k-", label=L"Fock $n=\bar N$"); ax[1].plot([], [], "k--", label=L"squeezed vacuum $\sinh^2r=\bar N$")
    ax[1].set_xlabel(L"$\Gamma_\phi t$ ($\gamma=0$, $b\to0$)"); ax[1].set_ylabel("min QCRB"); ax[1].legend(fontsize=5.8, loc="upper left", ncol=2)
    ax[2].plot([], [], "ko--", ms=2.5, lw=0.9, label=L"$\gamma t=0.1$ (engine)")
    ax[2].set_xlabel(L"$\Gamma_\phi t$ ($b\to0$)"); ax[2].set_ylabel("gain over best Fock state"); ax[2].set_ylim(0.9, nothing); ax[2].legend(fontsize=5.8, loc="upper right")
    panel_labels!(ax); fig.tight_layout(); save_paper(fig, "new_equal_energy")
end

# %%
let
    fig, ax = subplots(1, 2, figsize=W2)
    for (k, e) in enumerate(EXPS)
        for (F, ls) in ((1.0, "-"), (0.98, "--"))
            ax[1].semilogx(1e3 .* TS, [Q2D[(e.id, REF_SCHED, F, T)].gain for T in TS], EMK[e.id] * ls, color=COLORS[k], mfc=F == 1 ? COLORS[k] : "white", ms=4, lw=1.0, label=F == 1 ? e.id : nothing)
        end
        ax[2].loglog(1e3 .* TS, [1e3Q2D[(e.id, REF_SCHED, 1.0, T)].t for T in TS], EMK[e.id] * "-", color=COLORS[k], ms=4, lw=1.0)
        ax[2].loglog(1e3 .* TS, [1e3Q2D[(e.id, (2e-3, 50e-6, 1e-3), 1.0, T)].t for T in TS], EMK[e.id] * ":", color=COLORS[k], mfc="white", ms=4, lw=1.0)
        ax[2].axhline(1e3tnat(e), color=COLORS[k], lw=0.6, alpha=0.5)
        for T in TS
            q = Q2D[(e.id, REF_SCHED, 1.0, T)]
            ax[2].annotate(q.st[2] == 0 ? "$(q.st[1])" : "$(q.st[1])s", (1e3T, 1e3q.t), xytext=(3, -7), textcoords="offset points", fontsize=5.2, color=COLORS[k])
        end
    end
    ax[1].plot([], [], "k-", label=L"$F=1$"); ax[1].plot([], [], "k--", label=L"$F=0.98$")
    ax[1].set_xlabel(L"budget $T$ (ms)"); ax[1].set_ylabel("gain over one exposure"); ax[1].set_yscale("log"); ax[1].legend(fontsize=5.8, loc="upper left", ncol=2)
    ax[2].plot([], [], "k-", label="fast schedule"); ax[2].plot([], [], "k:", label="slow schedule"); ax[2].plot([], [], "k-", lw=0.6, alpha=0.5, label=L"natural round $x^*/\Gamma_L$")
    ax[2].set_xlabel(L"budget $T$ (ms)"); ax[2].set_ylabel(L"optimal round $t_{sig}^*$ (ms)"); ax[2].legend(fontsize=5.8, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, borderaxespad=0.2)
    ax[1].legend(fontsize=5.8, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=6, borderaxespad=0.2, columnspacing=0.8, handlelength=1.6)
    panel_labels!(ax; y=1.12); fig.tight_layout(); save_paper(fig, "new_schedule_experiments")
end

# %%
let
    fig, ax = subplots(1, 2, figsize=W2)
    e3 = "E3"
    for (k, n) in enumerate((0, 1, 3, 5))
        c = [r for r in Q3CURVES if r[1] == e3 && r[2] == n]
        ax[1].loglog([r[3] for r in c], [max(abs(r[4]), 1e-7) for r in c], "o-", color=COLORS[k], ms=2.5, lw=1.0, label="\$n=$n\$")
    end
    ax[1].axhline(0.01, color="k", lw=0.6, ls=":"); ax[1].axhline(0.10, color="k", lw=0.6, ls="--")
    ax[1].set_xlabel(L"per-round signal $M=b$"); ax[1].set_ylabel("|engine / Eq. (14) − 1|"); ax[1].legend(fontsize=5.8, loc="upper left", title="E3, natural round", title_fontsize=6)
    for (k, e) in enumerate(EXPS)
        rr3 = [r for r in Q3ROWS if r[1] == e.id]
        ax[2].semilogy([r[2] for r in rr3] .+ 0.12(k - 2.5), [r[4] for r in rr3], EMK[e.id], color=COLORS[k], ms=4.5, label=e.id)
        ax[2].semilogy([r[2] for r in rr3] .+ 0.12(k - 2.5), [r[5] for r in rr3], EMK[e.id], color=COLORS[k], mfc="white", ms=4.5)
    end
    nn = range(0, 5.3, length=50); Xn = sum(e.Gp * tnat(e) for e in EXPS) / length(EXPS)
    ax[2].semilogy(nn, sqrt.(Xn ./ (40 .* (nn .+ 1))), "k-", lw=0.8, label=L"$X=40b^2(n+1)$")
    ax[2].plot([], [], "ko", ms=4, label="1 %"); ax[2].plot([], [], "ko", mfc="white", ms=4, label="10 %")
    ax[2].set_xlabel(L"Fock number $n$"); ax[2].set_ylabel("signal where closed form fails"); ax[2].legend(fontsize=5.6, loc="lower left", ncol=3)
    panel_labels!(ax); fig.tight_layout(); save_paper(fig, "new_validity_experiments")
end

# %%
let
    fig, ax = subplots(1, 2, figsize=W2)
    u = 10 .^ range(-2, 1, length=200)
    ax[1].loglog(u, [1 / f(2x)^2 for x in u], "-", color=COLORS[1], label=L"Markov, $1/f(2t/T_2)^2$")
    ax[1].loglog(u, [1 / h0(sqrt(2) * x, 0.0)^2 for x in u], "--", color=COLORS[2], label=L"Gaussian, $1/h_0(\sqrt{2}\,t/T_2)^2$")
    ax[1].set_xlabel(L"round length $t/T_2$"); ax[1].set_ylabel("QCRB penalty (number-diagonal states)"); ax[1].legend(fontsize=6, loc="upper left")
    for (k, e) in enumerate(GEXP)
        g = [r for r in GROWS if r[1] == e.id]
        ax[2].semilogx([r[2] for r in g], [r[7] for r in g], "-", color=COLORS[k], label="$(e.id) Markov")
        ax[2].semilogx([r[2] for r in g], [r[11] for r in g], "--", color=COLORS[k], label="$(e.id) Gaussian")
        for r in g[1:3:end]; ax[2].annotate(r[9] == 0 ? "$(r[8])" : "$(r[8])s", (r[2], r[11]), xytext=(0, 3), textcoords="offset points", fontsize=5, color=COLORS[k], ha="center"); end
    end
    ax[2].set_xlabel(L"round length $t$ (ms)"); ax[2].set_ylabel("best state: gain over vacuum"); ax[2].legend(fontsize=5.8, loc="upper right")
    panel_labels!(ax); fig.tight_layout(); save_paper(fig, "new_gaussian_dephasing")
end

# %% [markdown]
# ## All checks

# %%
write_csv("checks.csv", ["group", "label", "value", "reference", "rel_diff", "tol", "pass"], [(c.group, c.label, c.value, c.ref, c.rel, c.tol, c.pass) for c in CHECKS])
for c in CHECKS; @printf("%-4s %-70s rel %.1e  %s\n", c.group, c.label, c.rel, c.pass ? "PASS" : "FAIL"); end
@printf("\n%d / %d checks pass (tolerance 5e-5)\n", count(c -> c.pass, CHECKS), length(CHECKS))
