"""Monte Carlo for the example of Corollary 1.2 (Section 5 of the paper).

Totally asymmetric zero-range process on the sites -L..0 with L = ceil(3t)+30,
rates A_i = (1 + sqrt(U_i))/2 (U_i uniform), a fresh environment for every
sample, i.i.d. geometric initial occupations with P(eta >= k) = (3/4)^k
(mean 3), no input at the left end; a particle leaving site 0 leaves the
window. Uniformisation: events at total rate L+1, each picks a site uniformly
and fires with probability A_site (if the site is occupied).

The window is large enough: eta_0(t) agrees with the infinite system unless an
increasing chain of clock rings crosses the L sites to the left of 0, which has
probability at most P(Poisson(t) >= L) (printed as 'trunc_bound').

Usage: python3 sim_zrp.py t seed N [narrow]  -> one line of key=value output.
"""
import math
import sys

import numpy as np


def averaged_critical_pmf(jmax, M=400000):
    # mu_*(j) = E[(1 - c/A)(c/A)^j], c/A = 1/(1+y), y = sqrt(U) with density 2y
    y = (np.arange(M) + 0.5) / M
    q = 1.0 / (1.0 + y)
    w = 2.0 * y * (1.0 - q)
    return np.array([np.mean(w * q ** j) for j in range(jmax)])


def pois_tail(m, t):
    # P(Poisson(t) >= m), computed in log space
    s = 0.0
    for j in range(m, m + 2000):
        s += math.exp(-t + j * math.log(t) - math.lgamma(j + 1))
    return s


def main():
    t = float(sys.argv[1])
    seed = int(sys.argv[2])
    N = int(sys.argv[3])
    rng = np.random.default_rng(seed)
    # default window 3t+30; optional 4th argument 'narrow' uses t + 8 sqrt(t) + 30
    # (the truncation bound P(Poisson(t) >= L) is printed either way)
    if len(sys.argv) > 4 and sys.argv[4] == "narrow":
        L = int(math.ceil(t + 8 * math.sqrt(t))) + 30
    else:
        L = int(math.ceil(3 * t)) + 30
    S = L + 1
    A = 0.5 + 0.5 * np.sqrt(rng.random((N, S)))
    eta = np.floor(np.log(rng.random((N, S))) / np.log(0.75)).astype(np.int32)
    nev = rng.poisson(S * t, size=N)
    idx = np.arange(N)
    Af = A.ravel()
    ef = eta.ravel()  # view: updates go to eta
    base = idx * S
    last = base + L
    for step in range(int(nev.max())):
        flat = base + rng.integers(0, S, size=N)
        u = rng.random(N)
        fire = (nev > step) & (u < Af[flat]) & (ef[flat] > 0)
        ff = flat[fire]
        ef[ff] -= 1
        ff = ff[ff != last[fire]]  # a particle leaving site 0 leaves the window
        ef[ff + 1] += 1
    x = eta[:, L].astype(np.int64)
    J = int(max(x.max() + 1, 400))
    crit = averaged_critical_pmf(J)
    emp = np.bincount(x, minlength=J) / N
    d_hat = 0.5 * np.abs(emp - crit).sum() + 0.5 * max(0.0, 1.0 - crit.sum())
    # noise floor of the plug-in distance: same N drawn from the critical law itself
    rng2 = np.random.default_rng(seed + 10 ** 6)
    yy = np.sqrt(rng2.random(N))
    qq = 1.0 / (1.0 + yy)
    xx = np.floor(np.log(rng2.random(N)) / np.log(qq)).astype(np.int64)
    J2 = int(max(xx.max() + 1, J))
    crit2 = averaged_critical_pmf(J2) if J2 > J else crit
    emp2 = np.bincount(xx, minlength=J2) / N
    floor = 0.5 * np.abs(emp2 - crit2).sum()
    p0 = float(np.mean(x == 0))
    se = math.sqrt(p0 * (1 - p0) / N)
    gap = crit[0] - p0
    print(f"t={t:g} seed={seed} N={N} L={L} mean_eta0={x.mean():.4f} "
          f"se_mean={x.std() / math.sqrt(N):.4f} d_hat={d_hat:.4f} noise_floor={floor:.4f} "
          f"t23_d_hat={t ** (2 / 3) * d_hat:.4f} P0={p0:.4f} se_P0={se:.4f} "
          f"Pcrit0={crit[0]:.6f} gap={gap:.4f} t13_gap={t ** (1 / 3) * gap:.4f} "
          f"t23_gap={t ** (2 / 3) * gap:.4f} trunc_bound={pois_tail(L, t):.2e}")


if __name__ == "__main__":
    main()
