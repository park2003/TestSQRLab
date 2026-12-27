"""
    PaperLib

Julia port of `crosscheck_python/paper_lib.py`: every closed form of the paper blueprint (`reorder.tex`, Eqs. 1–15),
plus thin wrappers around the 1113/1127 engine (`src/engine_1127.jl`, copied verbatim from the notebooks).

Protocol everywhere: SIGNAL (drive + noise for t_sig, Strang split) → SPLIT (instantaneous SDF
U = |+⟩⟨+|D(α) + |−⟩⟨−|D(−α)) → MEASURE (QFI of the 2×2 spin state).
Dimensionless units: t_sig = 1, so Gp, Gc, Gh are Γ·t_sig and b is the signal κ t_sig.

Two frames, as in paper_lib.py:
  * `:engine`    — real drive, generator G = a† − a, readout D(2iα), squeezer exp((r/2)(a² − a†²)) (1113 sign);
  * `:blueprint` — β = i b, generator G = i(a† + a), readout D(2a), squeezer exp((r/2)(a†² − a²)).
"""
module PaperLib

using LinearAlgebra, Printf
using SpecialFunctions: loggamma
using Roots: find_zero, Brent

include("engine_1127.jl")

export laguerre, qcrb_theory, displace_matrix, squeezed_fock, NoiseStep, apply_noise!, Drive, propagate,
       qcrb_from_state, readout_matrices, tail_population, f_drift, R_leaky, Y_STAR, X_NEVER, m_cross_last, m_peak,
       var_budget, Y_boundary, qcrb_small, refine_min, min_small, displace_exact, readouts, q_engine, Q,
       m_opt_budget, m_cross_general, m_opt_general,
       # paper_lib.py port
       squeezed_fock_frame, generator, propagate_general, liouvillian, brute_propagate, golden, choose_d, engine_state,
       qcrb_curve, qcrb_at, A_GRID, engine_min, f, thermal_dictionary, chi_thermal, B_var, lag, genlag, qcrb_th,
       gamma_eff, readout_roots, a_from_y, min_qcrb_th, y_opt0, Q0, floor_extreme, slope0, slope_draft_eq115,
       gamma_cross, lambertw_m1, m_cross, ystar_dead, var_floor_dead, Yx_dead, var_dead, Yx_fock_slope,
       var_fock_cool, m_cross_fock_formula, m_cross_fock_exact, qcrb_weak, qcrb_mixed, weak_series_state,
       refined_min, min_weak_series, qcrb_weak_series, qfi_strong, qfi_strong_AB, sdf_spin_state, qfi_eigen,
       qfi_from_C, ladder, apply_noise_any!, brentq

# ============================================================== states and operators
ladder(d) = diagm(1 => sqrt.(1.0:(d-1)))                          # annihilation a (same as engine)

"""S(r)|n⟩ in the given frame (`:engine` = 1113/QuantumOptics sign, `:blueprint` = draft Sec. II sign)."""
function squeezed_fock_frame(n::Int, r::Real, d::Int; frame::Symbol=:engine)
    pad = max(2d, d + 60)
    A = ladder(pad)
    v = zeros(pad); v[n+1] = 1.0
    if r != 0
        s = frame == :engine ? 1.0 : -1.0
        v = exp(s * 0.5 * r * (A * A - A' * A')) * v
    end
    v = v[1:d]
    return v ./ norm(v)
end

const RO_FRAME = Dict{Tuple{Int,Symbol,Int,Float64,Float64},Vector{Matrix{ComplexF64}}}()
const RO_FRAME_LOCK = ReentrantLock()
function readouts_frame(d, alphas, frame)
    key = (d, frame, length(alphas), Float64(first(alphas)), Float64(last(alphas)))
    lock(RO_FRAME_LOCK) do
        haskey(RO_FRAME, key) && return RO_FRAME[key]
        ro_budget!(RO_FRAME, length(alphas) * d^2 * 16)
        ph = frame == :engine ? 2im : 2.0
        RO_FRAME[key] = [displace_exact(ph * a, d) for a in alphas]
    end
end

tail3(ρ) = real(sum(ρ[i, i] for i in size(ρ, 1)-2:size(ρ, 1)))   # paper_lib tail_population (top 3 levels)

# ============================================================== engine: Eqs. (9)-(10)
"""Drive generator G with D(db) = exp(db G)."""
function generator(d; frame::Symbol=:engine)
    a = ladder(d)
    return frame == :engine ? complex(a' - a) : im * (a' + a)
end

"""Exact noise step on ANY operator (complex, non-Hermitian): the 1113 T^(k) blocks applied to the super- and
subdiagonals separately. Same blocks as `apply_noise!` (which assumes a real symmetric ρ)."""
function apply_noise_any!(ρ::AbstractMatrix{<:Number}, ns::NoiseStep, buf::Vector{ComplexF64})
    if ns.diagonal_only
        ρ .*= ns.mask
        return ρ
    end
    d = size(ρ, 1)
    @inbounds for k in 0:(d-1)
        len = d - k; Ek = ns.E[k+1]
        for i in 1:len
            s = zero(ComplexF64)
            for j in 1:len; s += Ek[i, j] * ρ[j, j+k]; end
            buf[i] = s
        end
        for i in 1:len; ρ[i, i+k] = buf[i]; end
        k == 0 && continue
        for i in 1:len
            s = zero(ComplexF64)
            for j in 1:len; s += Ek[i, j] * ρ[j+k, j]; end
            buf[i] = s
        end
        for i in 1:len; ρ[i+k, i] = buf[i]; end
    end
    return ρ
end

"""Eq. (10) for any ρ0 and frame: ρ_N and ∂ρ_N/∂b. scheme = :strang (1113 engine) or :lie (first order)."""
function propagate_general(rho0::AbstractMatrix, b, Gp=0.0, Gc=0.0, Gh=0.0; steps=nothing, frame::Symbol=:engine,
                           scheme::Symbol=:strang)
    d = size(rho0, 1)
    S = steps === nothing ? max(64, ceil(Int, 30 * max(Gp, Gc, Gh))) : steps
    G = generator(d; frame=frame)
    D = exp((b / S) .* G); Dd = Matrix(D')
    full = NoiseStep(Gp, Gc, Gh, 1.0 / S, d)
    ρ = Matrix{ComplexF64}(rho0); dρ = zeros(ComplexF64, d, d)
    t1 = similar(ρ); t2 = similar(ρ); buf = zeros(ComplexF64, d)
    if scheme == :strang
        half = NoiseStep(Gp, Gc, Gh, 0.5 / S, d)
        apply_noise_any!(ρ, half, buf)
        for s in 1:S
            mul!(t1, D, ρ); mul!(ρ, t1, Dd)
            mul!(t1, D, dρ); mul!(dρ, t1, Dd)
            mul!(t1, G, ρ); mul!(t2, ρ, G); @. dρ += (t1 - t2) / S
            ns = s == S ? half : full
            apply_noise_any!(ρ, ns, buf); apply_noise_any!(dρ, ns, buf)
        end
    else
        for s in 1:S
            mul!(t1, D, ρ); mul!(ρ, t1, Dd)
            mul!(t1, D, dρ); mul!(dρ, t1, Dd)
            mul!(t1, G, ρ); mul!(t2, ρ, G); @. dρ += (t1 - t2) / S
            apply_noise_any!(ρ, full, buf); apply_noise_any!(dρ, full, buf)
        end
    end
    return ρ, dρ
end

"""Dense generator of Eq. (1) on vec(ρ) (column-major), heating clamped at the cutoff like NoiseStep."""
function liouvillian(d, b, Gp, Gc, Gh; frame::Symbol=:engine)
    a = ladder(d); ad = Matrix(a'); Id = Matrix{Float64}(I, d, d); n = ad * a
    G = generator(d; frame=frame)
    L = b .* (kron(Id, G) .- kron(transpose(G), Id))                 # dρ/dt = b[G, ρ]
    Dsup(Lop, rate) = (LdL = Lop' * Lop; rate .* (kron(conj(Lop), Lop) .- 0.5 .* kron(Id, LdL) .- 0.5 .* kron(transpose(LdL), Id)))
    aad = a * ad; aad[end, end] = 0.0
    Lh = Gh .* (kron(ad, ad) .- 0.5 .* kron(Id, aad) .- 0.5 .* kron(transpose(aad), Id))
    return L .+ Dsup(a, Gc) .+ Lh .+ Dsup(n, Gp)
end

"""Exact Lindblad solution exp(L) vec(ρ0); derivative by central difference in b."""
function brute_propagate(rho0, b, Gp, Gc, Gh; frame::Symbol=:engine, h=1e-6)
    d = size(rho0, 1)
    ev(bb) = reshape(exp(liouvillian(d, bb, Gp, Gc, Gh; frame=frame)) * vec(Matrix{ComplexF64}(rho0)), d, d)
    return ev(b), (ev(b + h) .- ev(b - h)) ./ (2h)
end

function golden(fun, lo, hi; it=50)
    g = (sqrt(5) - 1) / 2
    c, e = hi - g * (hi - lo), lo + g * (hi - lo); fc, fe = fun(c), fun(e)
    for _ in 1:it
        if fc < fe; hi, e, fe = e, c, fc; c = hi - g * (hi - lo); fc = fun(c)
        else;       lo, c, fc = c, e, fe; e = lo + g * (hi - lo); fe = fun(e); end
    end
    return fc < fe ? (c, fc) : (e, fe)
end

"""Starting cutoff (paper_lib.choose_d); engine_state then grows d until the tail population is < 1e-10."""
function choose_d(n, r, b, Gp=0.0, Gc=0.0, Gh=0.0)
    bf = Gp + Gc - Gh > -5 ? b * f(Gp + Gc - Gh) : b
    hot = Gp > 1 ? 4b^2 / Gp * (n + 1) : 0.0
    # quanta added by the bath during one window, Gh (1 − e^{−K})/K with K = Gc − Gh (→ Gh/K, the steady state, for K ≫ 1).
    # paper_lib used Gh/max(K, 1e-3), which diverges for a balanced hot bath (Gc = Gh) and gave d ≈ 200 for 0.3 added quanta.
    K = Gc - Gh
    nth = Gh > 0 ? min(Gh / max(K, 1e-3), abs(K) < 1e-9 ? Gh : Gh * (1 - exp(-K)) / K) : 0.0
    sq = r != 0 ? ceil(46 / -log(tanh(abs(r))^2)) : 0.0
    # paper_lib's drive term 4 bf² (2n+1) scales like the variance and gives d ≈ 400 at b = 3, n = 5 (where d = 60 holds the
    # state to 1e-17); cap it at mean + 6σ of the displaced Fock state. For the Part 1–2 points (small b) the old term is the
    # smaller one, so their cutoffs are unchanged; engine_state still grows d until the tail is < tol.
    drive = min(ceil(4bf^2 * (2n + 1)), ceil(bf^2 + 6bf * sqrt(2(2n + 1))))
    # coherent part + drive-induced hot bath cannot spread the state beyond the noiseless displaced Fock state
    sig = min(drive + ceil(6hot), ceil(b^2 + 6b * sqrt(2(2n + 1))))
    return Int(floor(n + 16 + sq + sig + ceil(8min(nth, 20) + 4Gh)))
end

"""Adaptive cutoff (1127 q_engine rule): grow d until the top populations are < tol. Engine frame runs the 1127
real-valued `propagate`; the blueprint frame (or a non-default scheme) runs `propagate_general`."""
function engine_state(n, r, b, Gp=0.0, Gc=0.0, Gh=0.0; steps=nothing, frame::Symbol=:engine, d=nothing, tol=1e-10)
    d = d === nothing ? choose_d(n, r, b, Gp, Gc, Gh) : d
    local ρ, dρ
    for _ in 1:8
        ψ = squeezed_fock_frame(n, r, d; frame=frame)
        if frame == :engine
            S = steps === nothing ? max(64, ceil(Int, 30 * max(Gp, Gc, Gh))) : steps
            ρ, dρ = propagate(ψ, Drive(b, Gp, Gc, Gh; d=d, steps=S))
        else
            ρ, dρ = propagate_general(ψ * ψ', b, Gp, Gc, Gh; steps=steps, frame=frame)
        end
        tail3(ρ) < tol && return ρ, dρ
        d = Int(floor(d * 1.4)) + 4
    end
    return ρ, dρ
end

qfi_from_C(C, dC) = abs2(dC) + real(conj(C) * dC)^2 / max(1 - abs2(C), 1e-300)
trprod(V, ρ) = (s = zero(ComplexF64); @inbounds for j in axes(V, 2), i in axes(V, 1); s += V[j, i] * ρ[i, j]; end; s)

function qcrb_curve(ρ, dρ, alphas; frame::Symbol=:engine)
    Vs = readouts_frame(size(ρ, 1), alphas, frame)
    [1 / qfi_from_C(trprod(V, ρ), trprod(V, dρ)) for V in Vs]
end

function qcrb_at(ρ, dρ, a; frame::Symbol=:engine)
    V = displace_exact((frame == :engine ? 2im : 2.0) * a, size(ρ, 1))
    return 1 / qfi_from_C(trprod(V, ρ), trprod(V, dρ))
end

const A_GRID = collect(0.02:0.01:4.0)
"""min over the readout a of the engine QCRB (grid + golden section) and the optimal a."""
function engine_min(n, r, b, Gp=0.0, Gc=0.0, Gh=0.0; steps=nothing, frame::Symbol=:engine, alphas=A_GRID)
    ρ, dρ = engine_state(n, r, b, Gp, Gc, Gh; steps=steps, frame=frame)
    q = qcrb_curve(ρ, dρ, alphas; frame=frame); k = argmin(q)
    lo, hi = alphas[max(k - 1, 1)], alphas[min(k + 1, end)]
    a, v = golden(x -> qcrb_at(ρ, dρ, x; frame=frame), lo, hi)
    return v < q[k] ? (v, a) : (q[k], alphas[k])
end

# ============================================================== closed forms
"""Eq. (4): leaky-integrator drift factor f(y) = (2/y)(1 − e^{−y/2})."""
f(y::Real) = abs(y) < 1e-10 ? 1 - y / 4 : 2 / y * (-expm1(-y / 2))

"""Eq. (5): (Γt, diffusion (2n̄+1)(1 − e^{−Γt})), analytic in K = Gc − Gh."""
function thermal_dictionary(Gc, Gh)
    K = Gc - Gh
    diff = abs(K) < 1e-12 ? (Gc + Gh) : (Gc + Gh) * (-expm1(-K)) / K
    return K, diff
end

"""Eq. (5): χ_th(η) = χ_0(η e^{−Γt/2}) exp[−(2n̄+1)/2 |η|² (1 − e^{−Γt})]."""
chi_thermal(eta, chi0, Gc, Gh) = ((K, diff) = thermal_dictionary(Gc, Gh); chi0(eta * exp(-K / 2)) * exp(-0.5 * diff * abs2(eta)))

B_var(r, Gc, Gh) = ((K, diff) = thermal_dictionary(Gc, Gh); diff + exp(-K - 2r))
lag(n, x) = laguerre(n, x)
"""Generalised Laguerre L_n^{(α)}(x) by upward recursion."""
function genlag(n::Int, α::Real, x::Real)
    n == 0 && return 1.0
    L0, L1 = 1.0, 1.0 + α - x
    for k in 1:n-1
        L0, L1 = L1, ((2k + 1 + α - x) * L1 - (k + α) * L0) / (k + 1)
    end
    return L1
end
dlag(n, x) = n == 0 ? 0.0 : -genlag(n - 1, 1, x)                   # L_n'(x) = −L_{n−1}^{(1)}(x)

"""Eq. (6), exact for Gp = 0, any signal, any n, r, n̄."""
function qcrb_th(a, n, r=0.0, Gc=0.0, Gh=0.0)
    K, _ = thermal_dictionary(Gc, Gh)
    return exp(4a^2 * B_var(r, Gc, Gh)) / (16a^2 * f(K)^2 * lag(n, 4a^2 * exp(-K - 2r))^2)
end

"""Eq. (7): γ_eff = 1 + (2n̄+1)e^{2r}(e^{Γt} − 1) = e^{Γt+2r} B_var."""
gamma_eff(r, Gc, Gh) = ((K, _) = thermal_dictionary(Gc, Gh); exp(K + 2r) * B_var(r, Gc, Gh))

brentq(h, a, b) = find_zero(h, (a, b), Brent())

"""Eq. (7): all positive roots of L_n(y) − g y L_n(y) + 2y L_n'(y) = 0 (one per Laguerre lobe)."""
function readout_roots(n, g=1.0; ymax=80.0)
    h(y) = lag(n, y) - g * y * lag(n, y) + 2y * dlag(n, y)
    lo = log10(min(1e-6, 1e-3 / g))
    ys = vcat(10 .^ range(lo, -2, length=3000), collect(range(1e-2, ymax, length=40001))[2:end])
    v = h.(ys)
    idx = findall(i -> sign(v[i]) != sign(v[i+1]), 1:length(v)-1)
    return [brentq(h, ys[i], ys[i+1]) for i in idx]
end

a_from_y(y, r, Gc, Gh) = ((K, _) = thermal_dictionary(Gc, Gh); sqrt(y * exp(K + 2r)) / 2)

"""Global minimum of Eq. (6) from the roots of Eq. (7): (QCRB, a, y)."""
function min_qcrb_th(n, r=0.0, Gc=0.0, Gh=0.0)
    ys = readout_roots(n, gamma_eff(r, Gc, Gh))
    cand = [(qcrb_th(a_from_y(y, r, Gc, Gh), n, r, Gc, Gh), a_from_y(y, r, Gc, Gh), y) for y in ys]
    return minimum(cand)
end

y_opt0(n) = readout_roots(n, 1.0)[end]
"""QCRB_0(n, r) = e^y / (4 e^{2r} y L_n(y)²) at the largest noiseless root."""
Q0(n, r=0.0) = (y = y_opt0(n); exp(y) / (4exp(2r) * y * lag(n, y)^2))

"""Eq. (7): Γt → ∞ floor e(2n̄+1)(Γt)²/16."""
floor_extreme(Gc, Gh) = ((K, _) = thermal_dictionary(Gc, Gh); ℯ * (Gc + Gh) / (Gc - Gh) / 16 * K^2)

"""Eq. (8): d ln min QCRB / d(Γt) at 0 = y_{n,0} e^{2r} (2n̄+1) − 1/2."""
slope0(n, r=0.0, nbar=0.0) = y_opt0(n) * exp(2r) * (2nbar + 1) - 0.5
slope_draft_eq115(n, r=0.0, nbar=0.0) = exp(2r) * (2nbar + 1) * (y_opt0(n) - 1) + 0.5
"""Eq. (8): first-order crossover (Γt) of states nA, nB with equal r."""
gamma_cross(nA, nB, r=0.0, nbar=0.0) = (log(Q0(nB, r)) - log(Q0(nA, r))) / (exp(2r) * (2nbar + 1) * (y_opt0(nA) - y_opt0(nB)))

# ---------------------------------------------------------------- Sec. V scheduling
"""Lambert W, lower branch W_{−1}(x), x ∈ [−1/e, 0) (Halley iteration)."""
function lambertw_m1(x::Real)
    (-exp(-1) <= x < 0) || throw(DomainError(x, "W_{-1} needs -1/e <= x < 0"))
    if x < -0.25
        p = -sqrt(2 * (1 + ℯ * x)); w = -1 + p - p^2 / 3 + 11 / 72 * p^3
    else
        L1 = log(-x); L2 = log(-L1); w = L1 - L2 + L2 / L1
    end
    for _ in 1:100
        ew = exp(w); fw = w * ew - x
        wn = w - fw / (ew * (w + 1) - (w + 2) * fw / (2w + 2))
        abs(wn - w) <= 1e-15 * abs(wn) && return wn
        w = wn
    end
    return w
end

"""first integer m > 1 at which repetition wins (draft eqs. 167–169) = 1127 m_cross + 1."""
function m_cross(x)
    x >= 2log(1 + sqrt(2)) && return 2
    c = -expm1(-x / 2); m = 1 / c^2
    for _ in 1:100; m = (-expm1(-m * x / 2) / c)^2; end
    k = max(2, floor(Int, m) - 2)
    while R_leaky(k, x) >= 1; k += 1; end
    while k > 2 && R_leaky(k - 1, x) < 1; k -= 1; end
    return k
end

"""Eq. (12): optimal per-round noise with dead time d = Γ t_d."""
ystar_dead(d) = -2lambertw_m1(-exp(-(1 + d) / 2) / 2) - 1 - d
"""Eq. (12): Var(M_tot)_min / (Y_tot QCRB_0)."""
var_floor_dead(d) = (y = ystar_dead(d); (1 + d + y)^2 / (4(y + d)))
"""Eq. (12): total budget above which two rounds beat one, dead time d per round."""
Yx_dead(d) = (q = exp(-d / 2); 2d - 4log((sqrt(2) - sqrt(2 - 4(sqrt(2) - 1) * q)) / (2q)))
"""Var(M_tot; m)/QCRB_0 with m rounds of signal time Y/m − d each."""
var_dead(m, Y, d) = (x = Y / m - d; x <= 0 ? Inf : Y^2 / (4m * (-expm1(-x / 2))^2))

"""Eq. (13): fixed-T first-order estimate 2 ln 2 / (y_{n,0} − 1/2)."""
Yx_fock_slope(n) = 2log(2) / (y_opt0(n) - 0.5)
"""Var(M; m) for a Fock state under pure cooling, exact (Eq. 6 in Eq. 11)."""
var_fock_cool(m, n, Y) = m * min_qcrb_th(n, 0.0, Y / m, 0.0)[1]
"""Eq. (13): m_× = ceil(16 QCRB(x) / (e x²))."""
m_cross_fock_formula(n, x) = ceil(Int, 16min_qcrb_th(n, 0.0, x, 0.0)[1] / (ℯ * x^2))
"""first m ≥ 2 with m QCRB(x) < QCRB(m x), exact Eq. (6)."""
function m_cross_fock_exact(n, x; mmax=10^7)
    q1 = min_qcrb_th(n, 0.0, x, 0.0)[1]
    g(m) = m * q1 - min_qcrb_th(n, 0.0, m * x, 0.0)[1]
    for m in 2:200
        g(m) < 0 && return m
    end
    lo, hi = 200, 400
    while g(hi) >= 0
        lo, hi = hi, 2hi
        hi > mmax && return nothing
    end
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        g(mid) >= 0 ? (lo = mid) : (hi = mid)
    end
    return hi
end

# ---------------------------------------------------------------- dephasing closed forms
"""Eq. (14): QCRB_0(n)/f(Gp)² (b → 0, number-diagonal state)."""
qcrb_weak(n, Gp) = Q0(n) / f(Gp)^2
"""Eq. (14b): weak force, Fock state, any mix: Eq. (6) with f(Gc − Gh) → f(Gp + Gc − Gh)."""
qcrb_mixed(a, n, Gp, Gc, Gh) = qcrb_th(a, n, 0.0, Gc, Gh) * (f(Gc - Gh) / f(Gp + Gc - Gh))^2

"""Eq. (14c): (ρ_t, ∂ρ_t/∂b) at b → 0, pure dephasing, ANY ρ0 (exact time integral)."""
function weak_series_state(rho0::AbstractMatrix, Gp; frame::Symbol=:engine)
    d = size(rho0, 1); G = generator(d; frame=frame); x = Gp
    Dl = [Float64((j - k)^2) for j in 0:d-1, k in 0:d-1]
    function h(A, B)
        u = x * (B - A) / 2
        abs(u) > 1e-12 ? (exp(-x * A / 2) - exp(-x * B / 2)) / u : exp(-x * A / 2)
    end
    dr = zeros(ComplexF64, d, d)
    @inbounds for k in 1:d, j in 1:d
        s = zero(ComplexF64)
        for l in 1:d
            G[j, l] != 0 && (s += G[j, l] * rho0[l, k] * h(Dl[j, k], Dl[l, k]))
            G[l, k] != 0 && (s -= rho0[j, l] * G[l, k] * h(Dl[j, k], Dl[j, l]))
        end
        dr[j, k] = s
    end
    return rho0 .* exp.(-x .* Dl ./ 2), dr
end

"""grid search + golden refinement (1125 refine_min, paper_lib.refined_min): (value, argmin)."""
function refined_min(fun, grid)
    v = [fun(x) for x in grid]; k = argmin(v)
    a, fa = golden(fun, grid[max(k - 1, 1)], grid[min(k + 1, end)])
    return fa < v[k] ? (fa, a) : (v[k], grid[k])
end

function min_weak_series(rho0, Gp; frame::Symbol=:engine, alphas=collect(0.05:0.01:2.99))
    rT, dr = weak_series_state(rho0, Gp; frame=frame)
    q = qcrb_curve(rT, dr, alphas; frame=frame); k = argmin(q)
    a, v = golden(x -> qcrb_at(rT, dr, x; frame=frame), alphas[max(k - 1, 1)], alphas[min(k + 1, end)])
    return v < q[k] ? (v, a) : (q[k], alphas[k])
end

"""Eq. (14c) at readout a."""
qcrb_weak_series(rho0, Gp, a; frame::Symbol=:engine) = ((rT, dr) = weak_series_state(rho0, Gp; frame=frame); qcrb_at(rT, dr, a; frame=frame))

"""Eq. (15), one round: 64a²V²/X² [1 + 16a²b²/(1 − V²)], V = e^{−2a²(1+2Γ_β)} L_n(4a²), Γ_β = 4b²/X."""
function qfi_strong(a, n, X, b)
    Gb = 4b^2 / X
    V = exp(-2a^2 * (1 + 2Gb)) * lag(n, 4a^2)
    return 64a^2 * V^2 / X^2 * (1 + 16a^2 * b^2 / (1 - V^2))
end

"""Eq. (15): (QFI_A, QFI_B) for m rounds vs one accumulated shot (per-round signal b)."""
function qfi_strong_AB(a, n, X, b, m)
    Gb = 4b^2 / X
    V1 = exp(-2a^2 * (1 + 2Gb)) * lag(n, 4a^2)
    Vm = exp(-2a^2 * (1 + 2m * Gb)) * lag(n, 4a^2)
    A = m * 64a^2 * V1^2 / X^2 * (1 + 16a^2 * b^2 / (1 - V1^2))
    B = 64a^2 * Vm^2 / X^2 * (1 + 16a^2 * m^2 * b^2 / (1 - Vm^2))
    return A, B
end

# ---------------------------------------------------------------- the split and the measurement, explicitly
"""SPLIT + trace: U = |+⟩⟨+|D(A) + |−⟩⟨−|D(−A) on |↑⟩⟨↑| ⊗ ρ, A = a (blueprint) or i a (engine);
returns the 2×2 spin state in the {|+⟩, |−⟩} basis."""
function sdf_spin_state(rho_ho::AbstractMatrix, a; frame::Symbol=:blueprint, pad=nothing)
    d = size(rho_ho, 1); P = pad === nothing ? d + 40 : pad
    A = frame == :blueprint ? complex(a) : im * a
    Dp = displace_exact(A, P); Dm = displace_exact(-A, P)
    R = zeros(ComplexF64, P, P); R[1:d, 1:d] .= rho_ho
    U = (Dp, Dm); out = zeros(ComplexF64, 2, 2)
    for i in 1:2, k in 1:2
        out[i, k] = 0.5 * tr(U[i] * R * U[k]')
    end
    return out
end

"""Eq. (3) via the eigen-decomposition definition Σ 2|⟨i|∂ρ|j⟩|²/(λ_i + λ_j)."""
function qfi_eigen(rho, drho)
    F = eigen(Hermitian(Matrix(rho)))
    M = F.vectors' * drho * F.vectors
    tot = 0.0
    for i in eachindex(F.values), j in eachindex(F.values)
        s = F.values[i] + F.values[j]
        s > 1e-14 && (tot += 2abs2(M[i, j]) / s)
    end
    return tot
end

# ---------------------------------------------------------------- trap mapping (extends 1125 `round_plan`)
"""
    round_plan_dead(; Γφ, Γc=0, Γh=0, T, t_dead=0, ns=(0,1,3,5), M=nothing, mmax=200)

Fixed total time `T` [s] split into m rounds, each `t_sig = T/m − t_dead` of signal plus `t_dead` of reset/readout
(the Eq. 12 model). Rates in s⁻¹. Var(M_tot) with M_tot = κT for:
  * `:eq12`  — the leaky law (vacuum, Eq. 11 holds with Γ_L = Γφ + Γc − Γh): Y²QCRB₀/(4m(1 − e^{−x/2})²);
  * `:closed`— Fock n under the full noise mix, weak force (Eq. 14b), Var = T²/(m t²) · min_a QCRB(n; Γt);
  * `:engine`— the engine at finite signal, per-round b = κ t_sig with κ = M/T (only if `M` is given),
    scanned over m within ±3 of the closed-form optimum.
Returns a vector of NamedTuples (method, n, m_opt, t_sig, Var, Var_single, gain = Var(1 round)/Var(m_opt)).
"""
function round_plan_dead(; Γφ, Γc=0.0, Γh=0.0, T, t_dead=0.0, ns=(0, 1, 3, 5), M=nothing, mmax=200)
    ΓL = Γφ + Γc - Γh
    mtop = t_dead > 0 ? min(mmax, floor(Int, T / t_dead * (1 - 1e-9))) : mmax
    t_of(m) = T / m - t_dead
    ms = [m for m in 1:max(mtop, 1) if t_of(m) > 0]
    rows = NamedTuple[]
    v12(m) = (Y = ΓL * T; x = ΓL * t_of(m); Y^2 * Q0(0) / (4m * (-expm1(-x / 2))^2))
    v = v12.(ms); k = argmin(v)
    push!(rows, (method=:eq12, n=0, m_opt=ms[k], t_sig=t_of(ms[k]), Var=v[k], Var_single=v[1], gain=v[1] / v[k]))
    vcl(n, m) = (t = t_of(m); T^2 / (m * t^2) * min_small(n, Γφ * t, Γc * t, Γh * t))
    for n in ns
        v = [vcl(n, m) for m in ms]; k = argmin(v)
        push!(rows, (method=:closed, n=n, m_opt=ms[k], t_sig=t_of(ms[k]), Var=v[k], Var_single=v[1], gain=v[1] / v[k]))
        if M !== nothing
            κ = M / T
            veng(m) = (t = t_of(m); T^2 / (m * t^2) * Q(n, κ * t, Γφ * t, Γc * t, Γh * t))
            cand = unique(vcat(1, [m for m in ms[k]-3:ms[k]+3 if m in ms]))
            ve = veng.(cand); j = argmin(ve)
            push!(rows, (method=Symbol("engine_M=$M"), n=n, m_opt=cand[j], t_sig=t_of(cand[j]), Var=ve[j], Var_single=ve[1], gain=ve[1] / ve[j]))
        end
    end
    return rows
end
export round_plan_dead

end # module
