"""Closed forms and engine wrappers for the paper blueprint (1226 notebook).

Builds on engine.py (the Python port of the 1113 Julia engine) and adds the pieces that the Julia
notebooks 1125/1127 introduced after the port was written:
  * exact Laguerre displacement matrix elements (1127 `displace_exact`), no truncation at large alpha,
  * squeezed Fock initial states (1113 `squeezed_fock`, same sign convention),
  * an adaptive Fock cutoff (tail population < 1e-10) and 30 Strang steps per unit Gamma*t (1127 `q_engine`),
  * a general complex propagator, so the blueprint frame (beta = i b, readout D(2a)) can be run literally,
  * every closed form of the blueprint, Eqs. (1)-(15), plus the new results (mixed noise, squeezed weak force,
    dead time).

Protocol everywhere: WAIT/SIGNAL (drive + noise for t_sig, Strang split) -> SPLIT (instantaneous SDF
U = |+><+| D(alpha) + |-><-| D(-alpha)) -> MEASURE (spin; QFI of the 2x2 spin state).
Dimensionless units: t_sig = 1, so Gp, Gc, Gh are Gamma*t_sig and the drive total is the target signal b.
"""
import numpy as np
from scipy.linalg import expm
from scipy.special import gammaln, eval_genlaguerre, lambertw
from scipy.optimize import brentq, minimize_scalar
from numpy.polynomial.laguerre import lagval, lagder

from engine import ladder, NoiseStep, qfi_from_C, qcrb_theory as qcrb_theory_engine  # noqa: F401

# ============================================================== states and operators
def squeezed_fock(n, r, d, frame="engine"):
    """S(r)|n>.  frame='engine': S = exp((r/2)(a^2 - a^dag^2)) (1113 / QuantumOptics sign; squeezes the
    quadrature read by D(2i alpha)).  frame='blueprint': S = exp((r/2)(a^dag^2 - a^2)) (draft Sec. II sign,
    S^dag a S = a cosh r + a^dag sinh r; squeezes the quadrature read by D(2a))."""
    pad = max(2 * d, d + 60)
    A = ladder(pad)
    v = np.zeros(pad); v[n] = 1.0
    if r != 0:
        s = 1.0 if frame == "engine" else -1.0
        v = expm(s * 0.5 * r * (A @ A - A.T @ A.T)) @ v
    v = v[:d]
    return v / np.linalg.norm(v)


def displace_exact(xi, d):
    """<m|D(xi)|k> = sqrt(k!/m!) xi^(m-k) e^{-|xi|^2/2} L_k^(m-k)(|xi|^2), m >= k (Cahill-Glauber; draft eq. 30)."""
    x = abs(xi) ** 2
    D = np.zeros((d, d), complex)
    lg = gammaln(np.arange(d) + 1.0)
    for k in range(d):
        m = np.arange(k, d); a = m - k
        v = np.exp(0.5 * (lg[k] - lg[m]) - x / 2) * eval_genlaguerre(k, a, x) * np.power(complex(xi), a)
        D[m, k] = v
        D[k, m[1:]] = ((-1.0) ** a[1:]) * np.conj(v[1:])
    return D


_RO = {}
def readouts(d, alphas, frame="engine"):
    key = (d, frame, len(alphas), float(alphas[0]), float(alphas[-1]))
    if key not in _RO:
        ph = 2j if frame == "engine" else 2.0
        _RO[key] = np.array([displace_exact(ph * a, d) for a in alphas])
    return _RO[key]


def tail_population(rho, k=3):
    return float(np.real(np.trace(rho[-k:, -k:])))


# ============================================================== engine: Eqs. (9)-(10)
def generator(d, frame="engine"):
    """Drive generator G with D(db) = exp(db G).  engine frame: real drive, G = a^dag - a.
    blueprint frame: beta = i b, D(i db) = exp(i db (a^dag + a)), so G = i (a^dag + a)."""
    a = ladder(d)
    return a.T - a if frame == "engine" else 1j * (a.T + a)


def propagate(rho0, b, Gp=0.0, Gc=0.0, Gh=0.0, steps=None, frame="engine", scheme="strang"):
    """Eq. (10): rho_N and d rho_N / d b after the noisy signal drive.  scheme='strang' (palindromic,
    the 1113 engine) or 'lie' (first-order E(dt) U, for the convergence comparison)."""
    d = rho0.shape[0]
    S = steps or max(64, int(np.ceil(30 * max(Gp, Gc, Gh))))
    G = generator(d, frame)
    D = expm((b / S) * G)
    Dd = D.conj().T
    full = NoiseStep(Gp, Gc, Gh, 1.0 / S, d)
    rho = rho0.astype(complex)
    drho = np.zeros_like(rho)
    if scheme == "strang":
        half = NoiseStep(Gp, Gc, Gh, 0.5 / S, d)
        rho = half.apply(rho)
        for s in range(1, S + 1):
            rho = D @ rho @ Dd
            drho = D @ drho @ Dd + (G @ rho - rho @ G) / S
            ns = half if s == S else full
            rho = ns.apply(rho); drho = ns.apply(drho)
    else:
        for s in range(S):
            rho = D @ rho @ Dd
            drho = D @ drho @ Dd + (G @ rho - rho @ G) / S
            rho = full.apply(rho); drho = full.apply(drho)
    return rho, drho


def liouvillian(d, b, Gp, Gc, Gh, frame="engine"):
    """Dense generator of Eq. (1) on vec(rho) (row-major), for brute-force checks (small d only)."""
    a = ladder(d); ad = a.T; I = np.eye(d); n = ad @ a
    G = generator(d, frame)
    L = b * (np.kron(G, I) - np.kron(I, G.T))                    # d rho/dt = b [G, rho]   (t_sig = 1)
    def D(Lop, rate):
        LdL = Lop.conj().T @ Lop
        return rate * (np.kron(Lop, Lop.conj()) - 0.5 * np.kron(LdL, I) - 0.5 * np.kron(I, LdL.T))
    # heating anticommutator clamped at the cutoff exactly as engine.NoiseStep (<N|a a^dag|N> -> 0)
    aad = a @ ad; aad[-1, -1] = 0.0
    Lh = Gh * (np.kron(ad, ad.conj()) - 0.5 * np.kron(aad, I) - 0.5 * np.kron(I, aad.T))
    return L + D(a, Gc) + Lh + D(n, Gp)


def brute_propagate(rho0, b, Gp, Gc, Gh, frame="engine", h=1e-6):
    """Exact Lindblad solution exp(L) vec(rho0); derivative by central difference in b."""
    d = rho0.shape[0]
    ev = lambda bb: (expm(liouvillian(d, bb, Gp, Gc, Gh, frame)) @ rho0.reshape(-1).astype(complex)).reshape(d, d)
    return ev(b), (ev(b + h) - ev(b - h)) / (2 * h)


def golden(fun, lo, hi, it=50):
    g = (np.sqrt(5) - 1) / 2
    c, e = hi - g * (hi - lo), lo + g * (hi - lo); fc, fe = fun(c), fun(e)
    for _ in range(it):
        if fc < fe: hi, e, fe = e, c, fc; c = hi - g * (hi - lo); fc = fun(c)
        else:       lo, c, fc = c, e, fe; e = lo + g * (hi - lo); fe = fun(e)
    return (c, fc) if fc < fe else (e, fe)


def choose_d(n, r, b, Gp=0.0, Gc=0.0, Gh=0.0):
    """starting cutoff: squeezing tail + displaced-Fock spread of the achieved signal b f(Gamma_L) + the
    drive-induced hot bath 4 b^2/Gp of strong dephasing + thermal occupation; engine_state then grows d
    until the tail population is < 1e-10."""
    bf = b * f(Gp + Gc - Gh) if Gp + Gc - Gh > -5 else b
    hot = 4 * b ** 2 / Gp * (n + 1) if Gp > 1 else 0.0
    nth = Gh / max(Gc - Gh, 1e-3) if Gh > 0 else 0.0
    sq = np.ceil(46 / -np.log(np.tanh(abs(r)) ** 2)) if r != 0 else 0   # tanh^{2k} r tail < 1e-10
    return int(n + 16 + sq + np.ceil(4 * bf ** 2 * (2 * n + 1)) + np.ceil(6 * hot) + np.ceil(8 * min(nth, 20) + 4 * Gh))


def engine_state(n, r, b, Gp=0.0, Gc=0.0, Gh=0.0, steps=None, frame="engine", d=None, tol=1e-10):
    """Adaptive cutoff (1127 q_engine): grow d until the top populations are < tol."""
    d = d or choose_d(n, r, b, Gp, Gc, Gh)
    for _ in range(8):
        rho, drho = propagate(np.outer(*(2 * [squeezed_fock(n, r, d, frame)])), b, Gp, Gc, Gh, steps, frame)
        if tail_population(rho) < tol:
            return rho, drho
        d = int(d * 1.4) + 4
    return rho, drho


def qcrb_curve(rho, drho, alphas, frame="engine"):
    Vs = readouts(rho.shape[0], alphas, frame)
    C = np.einsum("aij,ji->a", Vs, rho); dC = np.einsum("aij,ji->a", Vs, drho)
    return 1.0 / (np.abs(dC) ** 2 + np.real(np.conj(C) * dC) ** 2 / np.maximum(1 - np.abs(C) ** 2, 1e-300))


def qcrb_at(rho, drho, a, frame="engine"):
    V = displace_exact((2j if frame == "engine" else 2.0) * a, rho.shape[0])
    C, dC = np.trace(V @ rho), np.trace(V @ drho)
    return 1.0 / qfi_from_C(C, dC)


A_GRID = np.round(np.arange(0.02, 4.0001, 0.01), 4)
def engine_min(n, r, b, Gp=0.0, Gc=0.0, Gh=0.0, steps=None, frame="engine", alphas=A_GRID):
    """min over the readout a of the engine QCRB (grid + golden section), and the optimal a."""
    rho, drho = engine_state(n, r, b, Gp, Gc, Gh, steps, frame)
    q = qcrb_curve(rho, drho, alphas, frame); k = int(np.argmin(q))
    lo, hi = alphas[max(k - 1, 0)], alphas[min(k + 1, len(alphas) - 1)]
    a, v = golden(lambda x: qcrb_at(rho, drho, x, frame), lo, hi)
    return (v, a) if v < q[k] else (q[k], alphas[k])


# ============================================================== closed forms
def f(y):
    """Eq. (4): leaky-integrator drift factor f(y) = (2/y)(1 - e^{-y/2})."""
    y = np.asarray(y, float)
    out = np.where(np.abs(y) < 1e-10, 1 - y / 4, 2 / np.where(np.abs(y) < 1e-10, 1, y) * (-np.expm1(-y / 2)))
    return out if out.ndim else float(out)


def thermal_dictionary(Gc, Gh):
    """Eq. (5): Gamma t = (Gc - Gh) t and the diffusion (2 nbar + 1)(1 - e^{-Gamma t}), analytic in K = Gc - Gh."""
    K = Gc - Gh
    diff = (Gc + Gh) if abs(K) < 1e-12 else (Gc + Gh) * (-np.expm1(-K)) / K
    return K, diff


def chi_thermal(eta, chi0, Gc, Gh):
    """Eq. (5): chi_th(eta) = chi_0(eta e^{-Gamma t/2}) exp[-(2nbar+1)/2 |eta|^2 (1 - e^{-Gamma t})]."""
    K, diff = thermal_dictionary(Gc, Gh)
    return chi0(eta * np.exp(-K / 2)) * np.exp(-0.5 * diff * abs(eta) ** 2)


def B_var(r, Gc, Gh):
    K, diff = thermal_dictionary(Gc, Gh)
    return diff + np.exp(-K - 2 * r)


def lag(n, x):
    c = np.zeros(n + 1); c[n] = 1
    return lagval(x, c)


def qcrb_th(a, n, r=0.0, Gc=0.0, Gh=0.0):
    """Eq. (6), exact for Gp = 0, any signal, any n, r, nbar (Gc, Gh are Gamma*t_sig)."""
    K, _ = thermal_dictionary(Gc, Gh)
    return np.exp(4 * a ** 2 * B_var(r, Gc, Gh)) / (16 * a ** 2 * f(K) ** 2 * lag(n, 4 * a ** 2 * np.exp(-K - 2 * r)) ** 2)


def gamma_eff(r, Gc, Gh):
    """Eq. (7): gamma_eff = 1 + (2nbar+1) e^{2r} (e^{Gamma t} - 1) = e^{Gamma t + 2r} B_var."""
    K, _ = thermal_dictionary(Gc, Gh)
    return np.exp(K + 2 * r) * B_var(r, Gc, Gh)


def readout_roots(n, g=1.0, ymax=80.0):
    """Eq. (7): all positive roots of L_n(y) - g y L_n(y) + 2 y L_n'(y) = 0 (one per Laguerre lobe)."""
    c = np.zeros(n + 1); c[n] = 1; dc = lagder(c)
    h = lambda y: lagval(y, c) - g * y * lagval(y, c) + 2 * y * lagval(y, dc)
    ys = np.concatenate([np.logspace(np.log10(min(1e-6, 1e-3 / g)), -2, 3000), np.linspace(1e-2, ymax, 40001)[1:]])
    v = h(ys)
    idx = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
    return np.array([brentq(h, ys[i], ys[i + 1]) for i in idx])


def a_from_y(y, r, Gc, Gh):
    K, _ = thermal_dictionary(Gc, Gh)
    return np.sqrt(y * np.exp(K + 2 * r)) / 2


def min_qcrb_th(n, r=0.0, Gc=0.0, Gh=0.0):
    """Global minimum of Eq. (6) from the roots of Eq. (7) (the minimum may sit on an inner lobe)."""
    ys = readout_roots(n, gamma_eff(r, Gc, Gh))
    cand = [(qcrb_th(a_from_y(y, r, Gc, Gh), n, r, Gc, Gh), a_from_y(y, r, Gc, Gh), y) for y in ys]
    return min(cand)


def y_opt0(n):
    return readout_roots(n, 1.0)[-1]


def Q0(n, r=0.0):
    """QCRB_0(n, r) = e^{y}/(4 e^{2r} y L_n(y)^2) at the largest root of the noiseless Eq. (7)."""
    y = y_opt0(n)
    return np.exp(y) / (4 * np.exp(2 * r) * y * lag(n, y) ** 2)


def floor_extreme(Gc, Gh):
    """Eq. (7): Gamma t -> infinity limit, e(2nbar+1)/16 (Gamma t)^2 (Gamma = Gc - Gh > 0)."""
    K, diff = thermal_dictionary(Gc, Gh)
    nb21 = (Gc + Gh) / (Gc - Gh)
    return np.e * nb21 / 16 * K ** 2


def slope0(n, r=0.0, nbar=0.0):
    """Eq. (8): d ln min QCRB / d(Gamma t) at 0 = y_{n,0} e^{2r} (2nbar+1) - 1/2."""
    return y_opt0(n) * np.exp(2 * r) * (2 * nbar + 1) - 0.5


def slope_draft_eq115(n, r=0.0, nbar=0.0):
    return np.exp(2 * r) * (2 * nbar + 1) * (y_opt0(n) - 1) + 0.5


def gamma_cross(nA, nB, r=0.0, nbar=0.0):
    """Eq. (8): first-order crossover (Gamma t) of states nA, nB with equal r."""
    return (np.log(Q0(nB, r)) - np.log(Q0(nA, r))) / (np.exp(2 * r) * (2 * nbar + 1) * (y_opt0(nA) - y_opt0(nB)))


# ---------------------------------------------------------------- Sec. V scheduling
def R_leaky(m, x):
    """R(m) = m f(mx)^2 / f(x)^2 (draft eq. 163), from Eq. (11)."""
    return m * f(m * x) ** 2 / f(x) ** 2


Y_STAR = float(np.real(-2 * lambertw(-1 / (2 * np.sqrt(np.e)), -1) - 1))


def m_cross(x, mmax=10 ** 6):
    """first integer m > 1 at which repetition wins (draft eq. 167-169)."""
    if x >= 2 * np.log(1 + np.sqrt(2)):
        return 2
    c = -np.expm1(-x / 2); m = 1 / c ** 2
    for _ in range(100):
        m = (-np.expm1(-m * x / 2) / c) ** 2
    k = max(2, int(np.floor(m)) - 2)
    while R_leaky(k, x) >= 1: k += 1
    while k > 2 and R_leaky(k - 1, x) < 1: k -= 1
    return k


def ystar_dead(d):
    """Eq. (12): optimal per-round noise with dead time d = Gamma t_d."""
    return float(np.real(-2 * lambertw(-np.exp(-(1 + d) / 2) / 2, -1) - 1 - d))


def var_floor_dead(d):
    """Eq. (12): Var(M_tot)_min / (Y_tot QCRB_0)."""
    y = ystar_dead(d)
    return (1 + d + y) ** 2 / (4 * (y + d))


def Yx_dead(d):
    """Eq. (12): total budget above which two rounds beat one, with dead time d per round."""
    q = np.exp(-d / 2)
    return 2 * d - 4 * np.log((np.sqrt(2) - np.sqrt(2 - 4 * (np.sqrt(2) - 1) * q)) / (2 * q))


def var_dead(m, Y, d):
    """Var(M_tot; m)/QCRB_0 with m rounds, each of signal time Y/m - d (dimensionless)."""
    x = Y / m - d
    return np.inf if x <= 0 else Y ** 2 / (4 * m * (-np.expm1(-x / 2)) ** 2)


def Yx_fock_slope(n):
    """Eq. (13): fixed-T first-order estimate 2 ln 2 / (y_{n,0} - 1/2)."""
    return 2 * np.log(2) / (y_opt0(n) - 0.5)


def var_fock_cool(m, n, Y):
    """Var(M; m) for a Fock state under pure cooling, exact (Eq. (6) in Eq. (11))."""
    return m * min_qcrb_th(n, 0.0, Y / m, 0.0)[0]


def m_cross_fock_formula(n, x):
    """Eq. (13): m_x = ceil(16 QCRB(x) / (e x^2))."""
    return int(np.ceil(16 * min_qcrb_th(n, 0.0, x, 0.0)[0] / (np.e * x ** 2)))


def m_cross_fock_exact(n, x, mmax=10 ** 7):
    """first m >= 2 with m QCRB(x) < QCRB(m x), exact Eq. (6): linear scan to 200 (re-entrant windows live
    at small m), then geometric bracketing and integer bisection (single sign change beyond)."""
    q1 = min_qcrb_th(n, 0.0, x, 0.0)[0]
    g = lambda m: m * q1 - min_qcrb_th(n, 0.0, m * x, 0.0)[0]
    for m in range(2, 201):
        if g(m) < 0:
            return m
    lo, hi = 200, 400
    while g(hi) >= 0:
        lo, hi = hi, 2 * hi
        if hi > mmax: return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if g(mid) >= 0 else (lo, mid)
    return hi


# ---------------------------------------------------------------- dephasing closed forms
def qcrb_weak(n, Gp):
    """Eq. (14): QCRB_0(n)/f(Gp)^2 (b -> 0, number-diagonal state)."""
    return Q0(n) / f(Gp) ** 2


def qcrb_mixed(a, n, Gp, Gc, Gh):
    """Eq. (14b), new: weak force, Fock state, any mix: Eq. (6) with f(Gc - Gh) -> f(Gp + Gc - Gh)."""
    return qcrb_th(a, n, 0.0, Gc, Gh) * (f(Gc - Gh) / f(Gp + Gc - Gh)) ** 2


def weak_series_state(rho0, Gp, frame="engine"):
    """Eq. (14c) state and derivative (rho_t, d rho_t / d b) at b -> 0, pure dephasing, any rho0."""
    d = rho0.shape[0]; G = generator(d, frame); x = Gp
    j = np.arange(d); Dl = (j[:, None] - j[None, :]) ** 2.0
    def h(A, B):
        u = x * (B - A) / 2
        out = np.exp(-x * A / 2).astype(float)
        m = np.abs(u) > 1e-12
        out[m] = (np.exp(-x * A[m] / 2) - np.exp(-x * B[m] / 2)) / u[m]
        return out
    dr = np.zeros((d, d), complex)
    for l in range(d):
        dr += np.outer(G[:, l], rho0[l, :]) * h(Dl, np.broadcast_to(Dl[l, :][None, :], (d, d)))
        dr -= np.outer(rho0[:, l], G[l, :]) * h(Dl, np.broadcast_to(Dl[:, l][:, None], (d, d)))
    return rho0 * np.exp(-x * Dl / 2), dr


def refined_min(fun, grid):
    """grid search + golden-section refinement (as 1125 refine_min)."""
    v = np.array([fun(x) for x in grid]); k = int(np.argmin(v))
    a, fa = golden(fun, grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)])
    return (fa, a) if fa < v[k] else (v[k], grid[k])


def min_weak_series(rho0, Gp, frame="engine", alphas=None):
    alphas = np.round(np.arange(0.05, 3.0, 0.01), 4) if alphas is None else alphas
    rT, dr = weak_series_state(rho0, Gp, frame)
    q = qcrb_curve(rT, dr, alphas, frame); k = int(np.argmin(q))
    a, v = golden(lambda x: qcrb_at(rT, dr, x, frame), alphas[max(k - 1, 0)], alphas[min(k + 1, len(alphas) - 1)])
    return (v, a) if v < q[k] else (q[k], alphas[k])


def qcrb_weak_series(rho0, Gp, a, frame="engine"):
    """Eq. (14c), new: weak force, pure dephasing, ANY initial state (e.g. squeezed): exact time integral.
    C = Tr[D(.) (rho0 o e^{-x Delta/2})],  (d rho)_jk = sum_l G_jl rho0_lk h(D_jk, D_lk) - rho0_jl G_lk h(D_jk, D_jl)."""
    d = rho0.shape[0]; G = generator(d, frame); x = Gp
    j = np.arange(d); Dl = (j[:, None] - j[None, :]) ** 2.0
    def h(A, B):
        u = x * (B - A) / 2
        out = np.exp(-x * A / 2).astype(float)
        m = np.abs(u) > 1e-12
        out[m] = (np.exp(-x * A[m] / 2) - np.exp(-x * B[m] / 2)) / u[m]
        return out
    rT = rho0 * np.exp(-x * Dl / 2)
    dr = np.zeros((d, d), complex)
    for l in range(d):
        dr += np.outer(G[:, l], rho0[l, :]) * h(Dl, np.broadcast_to(Dl[l, :][None, :], (d, d)))
        dr -= np.outer(rho0[:, l], G[l, :]) * h(Dl, np.broadcast_to(Dl[:, l][:, None], (d, d)))
    return qcrb_at(rT, dr, a, frame)


def qfi_strong(a, n, X, b):
    """Eq. (15), one round: 64 a^2 V^2 / X^2 [1 + 16 a^2 b^2 / (1 - V^2)], V = e^{-2a^2(1+2 Gb)} L_n(4a^2)."""
    Gb = 4 * b ** 2 / X
    V = np.exp(-2 * a ** 2 * (1 + 2 * Gb)) * lag(n, 4 * a ** 2)
    return 64 * a ** 2 * V ** 2 / X ** 2 * (1 + 16 * a ** 2 * b ** 2 / (1 - V ** 2))


def qfi_strong_AB(a, n, X, b, m):
    """Eq. (15): (QFI_A, QFI_B) for m rounds vs one accumulated shot (per-round signal b)."""
    Gb = 4 * b ** 2 / X
    V1 = np.exp(-2 * a ** 2 * (1 + 2 * Gb)) * lag(n, 4 * a ** 2)
    Vm = np.exp(-2 * a ** 2 * (1 + 2 * m * Gb)) * lag(n, 4 * a ** 2)
    A = m * 64 * a ** 2 * V1 ** 2 / X ** 2 * (1 + 16 * a ** 2 * b ** 2 / (1 - V1 ** 2))
    B = 64 * a ** 2 * Vm ** 2 / X ** 2 * (1 + 16 * a ** 2 * m ** 2 * b ** 2 / (1 - Vm ** 2))
    return A, B


# ---------------------------------------------------------------- the split and the measurement, explicitly
def sdf_spin_state(rho_ho, a, frame="blueprint", pad=None):
    """SPLIT + trace: rho_full = U_SDF (|up><up| (x) rho_ho) U_SDF^dag, U = |+><+| D(A) + |-><-| D(-A),
    A = a (blueprint frame) or i a (engine frame); returns the 2x2 spin state in the {|+>, |->} basis."""
    d = rho_ho.shape[0]; P = pad or d + 40
    A = a if frame == "blueprint" else 1j * a
    Dp = displace_exact(A, P); Dm = displace_exact(-A, P)
    R = np.zeros((P, P), complex); R[:d, :d] = rho_ho
    out = np.zeros((2, 2), complex)
    for i, Ui in enumerate((Dp, Dm)):
        for k, Uk in enumerate((Dp, Dm)):
            out[i, k] = 0.5 * np.trace(Ui @ R @ Uk.conj().T)      # |up> = (|+> + |->)/sqrt2
    return out


def qfi_eigen(rho, drho):
    """Eq. (3) via the eigen-decomposition definition sum 2|<i|d rho|j>|^2/(l_i + l_j) (draft eq. 9)."""
    lam, U = np.linalg.eigh(rho)
    M = U.conj().T @ drho @ U
    tot = 0.0
    for i in range(len(lam)):
        for j in range(len(lam)):
            s = lam[i] + lam[j]
            if s > 1e-14:
                tot += 2 * abs(M[i, j]) ** 2 / s
    return tot
