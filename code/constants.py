"""Checks every numerical constant in the paper (output: data/constants.txt).

Uses mpmath (50 digits) for quadrature and closed forms, numpy for one Monte
Carlo check of the Beta-integral formula.
"""
import math

import mpmath as mp
import numpy as np

mp.mp.dps = 50
out = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


# ---------------------------------------------------------------- Corollary 1.2
b = c = mp.mpf(1) / 2
k = mp.mpf(2)
rho = mp.mpf(3)
gam = 1 + 1 / k
# A = c + b*y with y = U^(1/k); density of y is k*y^(k-1) on (0,1)
dens = lambda y: k * y ** (k - 1)
rho_star = mp.quad(lambda y: c / (b * y) * dens(y), [0, 1])
say("rho_* quadrature", mp.nstr(rho_star, 20), " closed form ck/(b(k-1)) =", mp.nstr(c * k / (b * (k - 1)), 20))
y0 = c / (b * rho)  # rho - c/(A-c) > 0  iff  y > c/(b rho)
H = mp.quad(lambda y: (rho - c / (b * y)) * dens(y), [y0, 1])
say("H quadrature", mp.nstr(H, 20), " claimed 4/3 =", mp.nstr(mp.mpf(4) / 3, 20))
C = b * mp.gamma(1 + 1 / k) / k
say("C = b Gamma(1+1/k)/k", mp.nstr(C, 20), " sqrt(pi)/8 =", mp.nstr(mp.sqrt(mp.pi) / 8, 20))
Delta = rho - rho_star
f = lambda s: (Delta - C * s ** (-gam)) / (H * s)
s0 = (C * (gam + 1) / Delta) ** (1 / gam)
say("s0 = (C(gamma+1)/Delta)^(1/gamma)", mp.nstr(s0, 20), " (5 sqrt(pi)/16)^(2/3) =",
    mp.nstr((5 * mp.sqrt(mp.pi) / 16) ** (mp.mpf(2) / 3), 20))
say("f(s0)", mp.nstr(f(s0), 20))
gen = gam * Delta / ((gam + 1) * H) * (Delta / ((gam + 1) * C)) ** (1 / gam)
say("general maximum gamma Delta/((gamma+1)H) (Delta/((gamma+1)C))^(1/gamma)", mp.nstr(gen, 20))
say("(9/20)(16/(5 sqrt pi))^(2/3)", mp.nstr(mp.mpf(9) / 20 * (16 / (5 * mp.sqrt(mp.pi))) ** (mp.mpf(2) / 3), 20))
grid = np.linspace(0.05, 5, 400001)
fv = (float(Delta) - float(C) * grid ** (-float(gam))) / (float(H) * grid)
say("grid argmax", grid[fv.argmax()], " grid max", fv.max())
say("averaged critical P(eta_0=0) = 2 ln 2 - 1 =", mp.nstr(2 * mp.log(2) - 1, 15),
    " quadrature", mp.nstr(mp.quad(lambda y: 2 * y * y / (1 + y), [0, 1]), 15))

# ------------------------------------------------- I_n = int F(1-F)^n = (b/k) B(1+1/k, n+1)
say("I_n checks: quadrature of int F(x)(1-F(x))^n dx against (b/k)B(1+1/k,n+1) and C n^-gamma")
for kk in [mp.mpf(3) / 2, mp.mpf(2), mp.mpf(3)]:
    for n in [5, 50, 500]:
        F = lambda x: ((x - c) / b) ** kk
        I = mp.quad(lambda x: F(x) * (1 - F(x)) ** n, [c, c + b / 4, c + b])
        Bf = b / kk * mp.beta(1 + 1 / kk, n + 1)
        As = b * mp.gamma(1 + 1 / kk) / kk * mp.mpf(n) ** (-(1 + 1 / kk))
        say(f"  k={mp.nstr(kk, 3)} n={n} quad={mp.nstr(I, 14)} beta={mp.nstr(Bf, 14)} "
            f"|diff|={mp.nstr(abs(I - Bf), 3)} asym={mp.nstr(As, 8)}")
rng = np.random.default_rng(1)
n, N = 20, 400000
Am = 0.5 + 0.5 * np.sqrt(rng.random((N, n + 1)))
mc = np.maximum(Am[:, 1:].min(1) - Am[:, 0], 0)
say(f"  Monte Carlo I_20 = {mc.mean():.6f} +- {mc.std() / math.sqrt(N):.6f}, formula "
    f"{mp.nstr(b / 2 * mp.beta(mp.mpf(3) / 2, 21), 8)}")

# ---------------------------------------------------------- exponential-moment bound
th = np.linspace(1e-6, 1, 1000001)
ratio = ((np.exp(th) - 1 - th) + (np.exp(-th) - 1 + th)) / th ** 2
say("max over (0,1] of [(e^th-1-th)+(e^-th-1+th)]/th^2 =", ratio.max(), "(<= 2 needed)")

# ---------------------------------------------------------------- Theorem 1.3
def pois_tail(m, t):
    return mp.mpf(1) - sum(mp.e ** (-t) * mp.mpf(t) ** j / mp.factorial(j) for j in range(m))


say("Poisson chain bound, m = ceil(2t+5): P(Pois(t)>=m) <= e^t 2^-m <= 1/32")
for t in [0.01, 0.5, 1, 5, 20, 60, 200]:
    m = math.ceil(2 * t + 5)
    p = pois_tail(m, t)
    bd = mp.e ** t * mp.mpf(2) ** (-m)
    say(f"  t={t} m={m} P={mp.nstr(p, 6)} e^t2^-m={mp.nstr(bd, 6)} ok={bool(p <= bd <= mp.mpf(1) / 32)}")
fr = lambda a, bb: mp.mpf(a) / bb
say("3/4 - 5/8 - 1/32 =", fr(3, 4) - fr(5, 8) - fr(1, 32), "= 3/32:", fr(3, 4) - fr(5, 8) - fr(1, 32) == fr(3, 32))
say("P(A >= 4/5) = 1 - (3/5)^2 =", 1 - fr(3, 5) ** 2, "; (3/32)(16/25) =", fr(3, 32) * fr(16, 25), "= 3/50")

# ---------------------------------------------------------------- Corollary 1.4 (a)
sp = mp.nsum(lambda j: mp.mpf(2) ** (-j) / (j * (j + 1)), [1, mp.inf])
EL = mp.nsum(lambda j: 1 / (j * (j + 1)), [1, mp.inf]) + (1 - sp)
say("sum_j 2^-j/(j(j+1)) =", mp.nstr(sp, 15), " 1 - ln 2 =", mp.nstr(1 - mp.log(2), 15))
say("E L =", mp.nstr(EL, 15), " 1 + ln 2 =", mp.nstr(1 + mp.log(2), 15))
for t in [1, 10, 100, 1e4, 1e8]:
    m = math.ceil(2 * t + 5)
    h = math.ceil(math.log2(2 * m))
    # finite sum up to j = 3000; beyond it (2^j - m) 2^-j/(j(j+1)) = 1/(j(j+1)) up to a factor
    # 1 - m 2^-j = 1 - O(10^-800), so the tail is 1/3001 to that accuracy
    ex = sum(max(mp.mpf(2) ** j - m, 0) * mp.mpf(2) ** (-j) / (j * (j + 1)) for j in range(1, 3001)) + mp.mpf(1) / 3001
    say(f"  t={t:g} m={m} h={h} (3/50)E(L-m)_+/EL={mp.nstr(fr(3, 50) * ex / EL, 6)} 3/(200h)={mp.nstr(fr(3, 200 * h), 6)}")

# ---------------------------------------------------------------- Corollary 1.4 (b)
# instance with r(t) = 1/log(t + e): t_j = max(j, smallest t with r(t) <= j^-3)
say("Corollary 1.4(b) instance, r(t) = 1/log(t+e):")
tot, mean_extra = mp.mpf(0), mp.mpf(0)
Ls = []
for j in range(1, 6):
    tj = max(mp.mpf(j), mp.e ** (mp.mpf(j) ** 3) - mp.e)
    mj = int(mp.ceil(2 * tj + 5))
    Lj = max(2 * mj, (Ls[-1] + 1) if Ls else 0)
    Ls.append(Lj)
    tot += mp.mpf(1) / (Lj * j * (j + 1))
    say(f"  j={j} t_j={mp.nstr(tj, 6)} r(t_j)={mp.nstr(1 / mp.log(tj + mp.e), 6)} "
        f"<= j^-3={mp.nstr(mp.mpf(j) ** -3, 6)} L_j>=2m_j: {Lj >= 2 * mj}")
say("  mass of the first five atoms", mp.nstr(tot, 6), "(<= 1/14 in general)")

with open("data/constants.txt", "w") as fh:
    fh.write("\n".join(out) + "\n")
