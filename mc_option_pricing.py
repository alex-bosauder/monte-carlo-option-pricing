"""
Monte Carlo option pricing and delta-hedging study.
All data in this file is SIMULATED. Nothing here is a statement about real markets.
Run:  python mc_option_pricing.py
Writes results.json and two figures (fig1_mc_error.png, fig2_hedging.png).
"""
import json
import numpy as np
from math import log, sqrt, exp
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(2026)
OUT = {}

# ------------------------------------------------------------------ Black-Scholes helpers
S0, K, r, sigma, T = 100.0, 100.0, 0.03, 0.20, 1.0

def bs_call(S, K, r, sig, T):
    d1 = (log(S / K) + (r + 0.5 * sig**2) * T) / (sig * sqrt(T))
    d2 = d1 - sig * sqrt(T)
    return S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)

def bs_delta(S, K, r, sig, T):
    d1 = (log(S / K) + (r + 0.5 * sig**2) * T) / (sig * sqrt(T))
    return norm.cdf(d1)

exact = bs_call(S0, K, r, sigma, T)
OUT["bs_call"] = exact

# ------------------------------------------------------------------ Part 1: European call, three estimators
def est_plain(n, g):
    z = g.standard_normal(n)
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * sqrt(T) * z)
    return np.mean(exp(-r * T) * np.maximum(ST - K, 0))

def est_anti(n, g):
    z = g.standard_normal(n // 2)
    z = np.concatenate([z, -z])
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * sqrt(T) * z)
    return np.mean(exp(-r * T) * np.maximum(ST - K, 0))

def est_cv(n, g):
    z = g.standard_normal(n)                # plain sampling, so the gain is from the control alone
    ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * sqrt(T) * z)
    pay = exp(-r * T) * np.maximum(ST - K, 0)
    ctrl = exp(-r * T) * ST          # known mean S0
    c = np.cov(pay, ctrl)[0, 1] / np.var(ctrl, ddof=1)
    return np.mean(pay - c * (ctrl - S0))

Ns = [10**3, 10**4, 10**5]
R = 200   # replications used to measure the error of each estimator
res = {"plain": [], "antithetic": [], "control": []}
for n in Ns:
    for name, f in [("plain", est_plain), ("antithetic", est_anti), ("control", est_cv)]:
        vals = np.array([f(n, rng) for _ in range(R)])
        res[name].append(float(np.sqrt(np.mean((vals - exact) ** 2))))   # RMSE vs exact
OUT["european_rmse"] = {"N": Ns, **res}
slopes = {k: float(np.polyfit(np.log(Ns), np.log(v), 1)[0]) for k, v in res.items()}
OUT["european_slopes"] = slopes
OUT["european_variance_reduction_at_1e5"] = {
    "antithetic_vs_plain": float((res["plain"][2] / res["antithetic"][2]) ** 2),
    "control_vs_plain": float((res["plain"][2] / res["control"][2]) ** 2),
}

fig, ax = plt.subplots(figsize=(6, 4))
for k, v in res.items():
    ax.loglog(Ns, v, "o-", label=f"{k} (slope {slopes[k]:.2f})")
ax.set_xlabel("number of paths N"); ax.set_ylabel("RMSE against Black-Scholes price")
ax.set_title("European call: Monte Carlo error"); ax.legend(); ax.grid(True, which="both", alpha=0.3)
fig.tight_layout(); fig.savefig("fig1_mc_error.png", dpi=170); plt.close(fig)

# ------------------------------------------------------------------ Part 2: arithmetic Asian call, geometric control variate
m = 52
t = np.linspace(T / m, T, m)

def geo_asian_call_exact():
    mu = log(S0) + (r - 0.5 * sigma**2) * T * (m + 1) / (2 * m)
    cov = sigma**2 * np.minimum.outer(t, t)
    v = cov.sum() / m**2
    d1 = (mu + v - log(K)) / sqrt(v)
    d2 = d1 - sqrt(v)
    return exp(-r * T) * (exp(mu + v / 2) * norm.cdf(d1) - K * norm.cdf(d2))

geo_exact = geo_asian_call_exact()

def simulate_paths(n, g):
    z = g.standard_normal((n // 2, m))
    z = np.vstack([z, -z])
    dt = T / m
    logret = (r - 0.5 * sigma**2) * dt + sigma * sqrt(dt) * z
    return S0 * np.exp(np.cumsum(logret, axis=1))

paths = simulate_paths(200_000, rng)
arith = exp(-r * T) * np.maximum(paths.mean(axis=1) - K, 0)
geo = exp(-r * T) * np.maximum(np.exp(np.log(paths).mean(axis=1)) - K, 0)
c = np.cov(arith, geo)[0, 1] / np.var(geo, ddof=1)
arith_cv = arith - c * (geo - geo_exact)
OUT["asian"] = {
    "geometric_exact": float(geo_exact), "geometric_mc": float(geo.mean()), "geometric_mc_se": float(geo.std(ddof=1) / sqrt(len(geo))),
    "plain_price": float(arith.mean()), "plain_se": float(arith.std(ddof=1) / sqrt(len(arith))),
    "cv_price": float(arith_cv.mean()), "cv_se": float(arith_cv.std(ddof=1) / sqrt(len(arith_cv))),
    "variance_reduction": float(arith.var(ddof=1) / arith_cv.var(ddof=1)),
    "beta": float(c),
}

# ------------------------------------------------------------------ Part 3: delta, three ways
n = 400_000
z = rng.standard_normal(n // 2); z = np.concatenate([z, -z])
def pay_from(S0_):
    ST = S0_ * np.exp((r - 0.5 * sigma**2) * T + sigma * sqrt(T) * z)
    return ST, exp(-r * T) * np.maximum(ST - K, 0)
ST, pay = pay_from(S0)
pathwise = exp(-r * T) * np.where(ST > K, ST / S0, 0.0)
h = 0.5
_, up = pay_from(S0 + h); _, dn = pay_from(S0 - h)    # same random numbers on both sides
fd = (up - dn) / (2 * h)
OUT["delta"] = {
    "exact": bs_delta(S0, K, r, sigma, T),
    "pathwise": float(pathwise.mean()), "pathwise_se": float(pathwise.std(ddof=1) / sqrt(n)),
    "finite_diff_common_rn": float(fd.mean()), "finite_diff_se": float(fd.std(ddof=1) / sqrt(n)),
}

# ------------------------------------------------------------------ Part 4: discrete delta-hedging error
mu = 0.08
nsteps_list = [4, 13, 52, 252]
npaths = 20_000
hedge_sd = []
for nst in nsteps_list:
    dt = T / nst
    z = rng.standard_normal((npaths, nst))
    S = np.empty((npaths, nst + 1)); S[:, 0] = S0
    S[:, 1:] = S0 * np.exp(np.cumsum((mu - 0.5 * sigma**2) * dt + sigma * sqrt(dt) * z, axis=1))
    cash = np.full(npaths, exact)               # sold the call, received the BS price
    delta_prev = np.zeros(npaths)
    for i in range(nst):
        tau = T - i * dt
        d1 = (np.log(S[:, i] / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
        delta = norm.cdf(d1)
        cash -= (delta - delta_prev) * S[:, i]   # buy more shares, funded from cash
        cash *= exp(r * dt)                      # cash grows at r
        delta_prev = delta
    final = cash + delta_prev * S[:, -1] - np.maximum(S[:, -1] - K, 0)
    hedge_sd.append(float(final.std(ddof=1)))
hs = float(np.polyfit(np.log(nsteps_list), np.log(hedge_sd), 1)[0])
OUT["hedging"] = {"rebalances": nsteps_list, "sd_of_pnl": hedge_sd, "slope": hs}

fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(nsteps_list, hedge_sd, "o-", label=f"simulated (slope {hs:.2f})")
ax.loglog(nsteps_list, [hedge_sd[0] * sqrt(nsteps_list[0] / x) for x in nsteps_list], "--", label="slope -0.5 reference")
ax.set_xlabel("rebalances per year"); ax.set_ylabel("std. dev. of hedging P&L")
ax.set_title("Discrete delta-hedging error"); ax.legend(); ax.grid(True, which="both", alpha=0.3)
fig.tight_layout(); fig.savefig("fig2_hedging.png", dpi=170); plt.close(fig)

json.dump(OUT, open("results.json", "w"), indent=1)
print(json.dumps(OUT, indent=1))
