# Engine and small-signal tools, copied verbatim from the Julia notebooks (no second engine):
#   * 1127_repeated_vs_accumulated_verification.ipynb, cells 3 and 4 (1113 engine + displace_exact + q_engine)
#   * 1125_squeezing_and_round_division.ipynb, cells 15, 17 and 19 (m_opt_budget, m_cross_general, m_opt_general)
# Only changes: printing/test `let` blocks dropped; 1127's `m_cross` (LAST m with R >= 1) renamed `m_cross_last`, because
# paper_lib.py / the paper use the FIRST m at which repetition wins (`PaperLib.m_cross` = m_cross_last + 1).
# Dimensionless units: Gphi, Gc, Gh are Γ·t_sig; β is the per-shot displacement.

# ---------------------------------------------------------------- 1127 cell 3
function laguerre(n::Int, x::Real)
    n == 0 && return 1.0
    Lm, L = 1.0, 1.0 - x
    for k in 1:(n-1)
        Lm, L = L, ((2k + 1 - x) * L - k * Lm) / (k + 1)
    end
    return L
end

function qcrb_theory(α::Real, n::Int; r::Real=0.0, Gc::Real=0.0, Gh::Real=0.0)
    K = Gc - Gh
    decay = exp(-K)
    diffusion = abs(K) < 1e-9 ? (Gc + Gh) : (Gc + Gh) * (1 - decay) / K     # (2n̄+1)(1 − e^{−Γt})
    f = abs(K) < 1e-9 ? 1.0 - K / 4 : (2 / K) * (1 - exp(-K / 2))           # laser-drift factor, eq. 71
    B = diffusion + decay * exp(-2r)                                        # B_var, eq. 107
    L = laguerre(n, 4α^2 * decay * exp(-2r))
    return exp(4α^2 * B) / (16α^2 * f^2 * L^2)
end

function displace_matrix(ξ::Number, d::Int; pad::Int=2d)
    a = diagm(1 => sqrt.(1:(pad-1)))
    return exp(ξ * a' - conj(ξ) * a)[1:d, 1:d]
end

# S(r)|n> with the QuantumOptics.squeeze(b, r) sign convention (r > 0 improves sensitivity, eq. 33)
function squeezed_fock(n::Int, r::Real, d::Int; pad::Int=2d)
    v = zeros(pad); v[n+1] = 1.0
    if r != 0
        a = diagm(1 => sqrt.(1:(pad-1)))
        v = exp((r / 2) * (a^2 - (a')^2)) * v
    end
    v = v[1:d]
    return v ./ norm(v)
end

struct NoiseStep
    E::Vector{Matrix{Float64}}
    diagonal_only::Bool
    mask::Matrix{Float64}
end

function NoiseStep(Gphi::Real, Gc::Real, Gh::Real, frac::Real, d::Int)
    N = d - 1
    mask = [exp(-0.5 * Gphi * frac * (i - j)^2) for i in 1:d, j in 1:d]            # eq. 124 / 145
    (Gc == 0 && Gh == 0) && return NoiseStep(Matrix{Float64}[], true, mask)
    up(j) = j < N ? j + 1.0 : 0.0
    E = Vector{Matrix{Float64}}(undef, d)
    for k in 0:N
        len = N - k + 1
        T = zeros(len, len)
        for i in 1:len
            m = i - 1
            T[i, i] = -0.5 * Gc * (2m + k) - 0.5 * Gh * (up(m) + up(m + k)) - 0.5 * Gphi * k^2
            i < len && (T[i, i+1] = Gc * sqrt((m + 1) * (m + k + 1)))               # cooling, eq. 142
            i > 1 && (T[i, i-1] = Gh * sqrt(m * (m + k)))                           # heating, eq. 143
        end
        E[k+1] = exp(T .* frac)
    end
    return NoiseStep(E, false, mask)
end

function apply_noise!(ρ::Matrix{Float64}, ns::NoiseStep, buf::Vector{Float64})
    if ns.diagonal_only
        ρ .*= ns.mask
        return ρ
    end
    d = size(ρ, 1)
    @inbounds for k in 0:(d-1)
        len = d - k
        Ek = ns.E[k+1]
        for i in 1:len
            s = 0.0
            for j in 1:len
                s += Ek[i, j] * ρ[j, j+k]
            end
            buf[i] = s
        end
        for i in 1:len
            ρ[i, i+k] = buf[i]; ρ[i+k, i] = buf[i]
        end
    end
    return ρ
end

default_steps(Gphi, Gc, Gh) = max(64, ceil(Int, 6 * max(Gphi, Gc, Gh)))

struct Drive
    D::Matrix{Float64}; Dt::Matrix{Float64}; G::Matrix{Float64}
    full::NoiseStep; half::NoiseStep; steps::Int
end

function Drive(β::Real, Gphi::Real, Gc::Real, Gh::Real; steps::Int=default_steps(Gphi, Gc, Gh), d::Int)
    a = diagm(1 => sqrt.(1:(d-1)))
    G = a' - a
    D = exp((β / steps) .* G)
    return Drive(D, Matrix(D'), G, NoiseStep(Gphi, Gc, Gh, 1 / steps, d), NoiseStep(Gphi, Gc, Gh, 0.5 / steps, d), steps)
end

# ρ(β) and ∂ρ/∂β after the noisy drive. Strang split: noise(½)·[drive·noise]^(S−1)·drive·noise(½).
function propagate(ψ0::Vector{Float64}, drv::Drive)
    d = length(ψ0); S = drv.steps
    ρ = ψ0 * ψ0'; dρ = zeros(d, d)
    t1 = similar(ρ); t2 = similar(ρ); buf = zeros(d)
    apply_noise!(ρ, drv.half, buf)
    for s in 1:S
        mul!(t1, drv.D, ρ);  mul!(ρ, t1, drv.Dt)
        mul!(t1, drv.D, dρ); mul!(dρ, t1, drv.Dt)
        mul!(t1, drv.G, ρ);  mul!(t2, ρ, drv.G)
        @. dρ += (t1 - t2) / S
        ns = s == S ? drv.half : drv.full
        apply_noise!(ρ, ns, buf); apply_noise!(dρ, ns, buf)
    end
    return ρ, dρ
end

# eq. 149–150: C = Tr[D(2iα)ρ],  QFI = |∂C|² + Re(C*∂C)² / (1 − |C|²)
function qcrb_from_state(ρ::Matrix{Float64}, dρ::Matrix{Float64}, V::Matrix{ComplexF64})
    C = zero(ComplexF64); dC = zero(ComplexF64)
    @inbounds for j in axes(V, 2), i in axes(V, 1)
        C += V[j, i] * ρ[i, j]; dC += V[j, i] * dρ[i, j]
    end
    qfi = abs2(dC) + real(conj(C) * dC)^2 / max(1 - abs2(C), 1e-300)
    return qfi > 0 ? 1 / qfi : Inf
end

readout_matrices(αs, d::Int) = [displace_matrix(2im * a, d) for a in αs]
alpha_grid(r; base=collect(0.05:0.015:2.6)) = base .* exp(r)
tail_population(ρ) = sum(@view ρ[diagind(ρ)[end-4:end]])      # population in the top 5 Fock levels

# ---------------------------------------------------------------- 1127 cell 4
f_drift(y) = abs(y) < 1e-12 ? 1.0 - y / 4 : (2 / y) * (-expm1(-y / 2))          # leaky-integrator factor
nu(y) = y / expm1(y / 2)
R_leaky(m, x) = m * f_drift(m * x)^2 / f_drift(x)^2
const Y_STAR = let y = 2.5; for _ in 1:200; y = 2log1p(y); end; y; end         # (1+y)e^{-y/2} = 1
const X_NEVER = 2log(1 + sqrt(2))
# 1127 `m_cross`: LAST m with R(m) >= 1
function m_cross_last(x)
    x >= X_NEVER && return 1
    s = -expm1(-x / 2); m = 1 / s^2
    for _ in 1:100; mn = (-expm1(-m * x / 2) / s)^2; abs(mn - m) <= 1e-13 * m && (m = mn; break); m = mn; end
    k = floor(Int, m)
    while R_leaky(k + 1, x) >= 1; k += 1; end
    while k > 1 && R_leaky(k, x) < 1; k -= 1; end
    return k
end
m_peak(x) = (c = unique(max.(1, [floor(Int, Y_STAR / x), ceil(Int, Y_STAR / x)])); c[argmax(R_leaky.(c, x))])
var_budget(m, Y) = m / f_drift(Y / m)^2                                         # Var(M; m) / QCRB_0
function Y_boundary(m)                                                          # m+1 rounds overtake m rounds
    h(w) = sqrt(m + 1) * sum(w^k for k in 0:m-1) - sqrt(m) * sum(w^k for k in 0:m)
    lo, hi = 0.0, 1.0 - 1e-15
    for _ in 1:200; mid = (lo + hi) / 2; h(mid) > 0 ? (lo = mid) : (hi = mid); end
    return -2m * (m + 1) * log((lo + hi) / 2)
end
qcrb_small(α, n; Gphi=0.0, Gc=0.0, Gh=0.0) = qcrb_theory(α, n; Gc=Gc, Gh=Gh) * (f_drift(Gc - Gh) / f_drift(Gphi + Gc - Gh))^2
function refine_min(f, grid; argout=false)                                      # grid search + golden section
    vals = f.(grid); k = argmin(vals)
    a, b = grid[max(k - 1, 1)], grid[min(k + 1, end)]
    g = (sqrt(5) - 1) / 2; c, d = b - g * (b - a), a + g * (b - a); fc, fd = f(c), f(d)
    for _ in 1:40
        if fc < fd; b, d, fd = d, c, fc; c = b - g * (b - a); fc = f(c)
        else;       a, c, fc = c, d, fd; d = a + g * (b - a); fd = f(d); end
    end
    best = min(fc, fd, vals[k])
    return argout ? (best, best == vals[k] ? grid[k] : (fc < fd ? c : d)) : best
end
min_small(n, gp, gc, gh) = refine_min(a -> qcrb_small(a, n; Gphi=gp, Gc=gc, Gh=gh), collect(0.02:0.01:4.0))

# exact ⟨m|D(ξ)|k⟩ = √(k!/m!) ξ^{m−k} e^{−|ξ|²/2} L_k^{(m−k)}(|ξ|²), m ≥ k
function displace_exact(ξ::Number, d::Int)
    x = abs2(ξ); D = zeros(ComplexF64, d, d)
    for k in 0:d-1, m in k:d-1
        a = m - k
        L0, L1 = 1.0, 1.0 + a - x
        Lk = k == 0 ? L0 : (for j in 1:k-1; L0, L1 = L1, ((2j + 1 + a - x) * L1 - (j + a) * L0) / (j + 1); end; L1)
        lpre = 0.5 * (loggamma(k + 1.0) - loggamma(m + 1.0)) - x / 2
        v = exp(lpre) * Lk * (a == 0 ? 1.0 : ξ^a)
        D[m+1, k+1] = v
        m != k && (D[k+1, m+1] = (-1)^a * conj(v))
    end
    return D
end

const RO = Dict{Tuple{Int,Float64},Tuple{Vector{Float64},Vector{Matrix{ComplexF64}}}}()
const RO_LOCK = ReentrantLock()
# Memory cap (1226): the readout caches hold ~400 complex d×d matrices per cutoff d; with adaptive cutoffs they used to
# grow to several GB and the OOM killer stopped the run. When a new entry would push a cache past RO_CAP_BYTES, the
# cache is emptied first (matrices still in use by another thread stay alive until that thread drops them).
const RO_CAP_BYTES = parse(Int, get(ENV, "PAPERLIB_RO_CAP_MB", "700")) * 2^20
cache_bytes(c) = sum((sum(sizeof, v isa Tuple ? v[2] : v; init=0) for v in values(c)); init=0)
ro_budget!(c, newbytes) = (cache_bytes(c) + newbytes > RO_CAP_BYTES && empty!(c); nothing)
function readouts(d, amax)
    lock(RO_LOCK) do
        haskey(RO, (d, amax)) && return RO[(d, amax)]
        αs = collect(0.05:0.01:amax)
        ro_budget!(RO, length(αs) * d^2 * 16)
        RO[(d, amax)] = (αs, [displace_exact(2im * a, d) for a in αs])
    end
end
# returns (QCRB for the per-shot displacement βtot, optimal α)
function q_engine(n, βtot, gp, gc, gh; ds=(21, 31, 41, 61, 91, 121, 161, 201), spg=30, amax=3.6, steps=nothing, r=0.0)
    for d in ds
        d < n + 12 + ceil(Int, 8sinh(r)^2) && continue
        st = steps === nothing ? max(64, ceil(Int, spg * max(gp, gc, gh))) : steps
        ρ, dρ = propagate(squeezed_fock(n, r, d), Drive(βtot, gp, gc, gh; d=d, steps=st))
        tail_population(ρ) < 1e-10 || continue
        αs, Vs = readouts(d, amax)
        vals = [qcrb_from_state(ρ, dρ, V) for V in Vs]; k = argmin(vals)
        q(α) = qcrb_from_state(ρ, dρ, displace_exact(2im * α, d))
        return refine_min(q, αs[max(k - 1, 1):min(k + 1, end)]; argout=true)
    end
    return (NaN, NaN)
end
Q(args...; kw...) = q_engine(args...; kw...)[1]

# ---------------------------------------------------------------- 1125 cells 15, 17, 19
function m_opt_budget(Y)
    c = unique(max.(1, [floor(Int, Y / Y_STAR), ceil(Int, Y / Y_STAR)]))
    return c[argmin(var_budget.(c, Y))]
end
function m_cross_general(n, gp, gc, gh; mmax=20000)
    q1 = min_small(n, gp, gc, gh); last = 1; below = false; wa = 0; wb = 0
    for m in 2:mmax
        R = m * q1 / min_small(n, m * gp, m * gc, m * gh)
        if R >= 1
            below ? (wa == 0 && (wa = m); wb = m) : (last = m)
        else
            below = true
        end
        below && m > 4max(last, wb) + 200 && break
    end
    return last, (wa == 0 ? nothing : (wa, wb))
end
function m_opt_general(n, GpT, GcT, GhT; mmax=ceil(Int, 3 * (GpT + GcT + GhT) / Y_STAR) + 4)
    v = [m * min_small(n, GpT / m, GcT / m, GhT / m) for m in 1:mmax]
    return argmin(v), v[1] / minimum(v)
end
