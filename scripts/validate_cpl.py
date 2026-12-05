"""Project every released posterior onto CPL and compare with the direct CPL fit to the same data.

For the free-growth posterior the CPL model predicts the growth factor too, from general relativity, so the projection
is compared with the same direct CPL fit as the baseline.

    python scripts/validate_cpl.py              # all posteriors, writes data/validation/<name>.json
    python scripts/validate_cpl.py baseline     # one
    python scripts/validate_cpl.py --table      # the table of the README

Uses the sampler settings of the paper (32 walkers, 30000 steps); this takes a few minutes per posterior.
"""
import json
import os
import sys
import time

import emcee
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hzpost import Posterior, available, background                  # noqa: E402
from hzpost.posterior import DATA                                    # noqa: E402

NAMES = ["w0", "wa", "h", "omega_cdm", "omega_b", "ln10^{10}A_s", "n_s", "tau"]
LO = np.array([-3.0, -5.0, 0.4])
HI = np.array([1.0, 3.0, 0.9])


def log_posterior(p, post):
    w0, wa, h = p[:, 0:1], p[:, 1:2], p[:, 2:3]
    theta = p[:, 3:]
    z = post.z_nodes[None, :]
    hubble = lambda zz: background.hubble(zz, h, theta[:, 0:1], theta[:, 1:2], background.cpl_density(zz, w0, wa))
    D = background.growth(post.z_nodes_D, hubble, theta[:, 0:1], theta[:, 1:2]) if post.free_growth else None
    inside = np.all((p[:, :3] > LO) & (p[:, :3] < HI), axis=1)
    return np.where(inside, post.log_likelihood(hubble(z), theta, D), -np.inf)


def weighted_quantiles(x, w, q):
    i = np.argsort(x)
    c = np.cumsum(w[i]) / w.sum()
    return np.interp(q, c, x[i])


def summary(w0, wa, w=None, z_p=None):
    """Medians and 68% intervals of w0, wa and w_p = w0 + (1 - a_p) wa. By default a_p decorrelates w_p and wa;
    pass z_p to evaluate w_p at another pivot (the direct fits are compared at the pivot of the projection)."""
    w = np.ones(len(w0)) if w is None else w
    C = np.cov(np.vstack([w0, wa]), aweights=w)
    a_p = 1.0 + C[0, 1] / C[1, 1] if z_p is None else 1.0 / (1.0 + z_p)
    wp = w0 + (1.0 - a_p) * wa
    mean = np.array([np.average(w0, weights=w), np.average(wa, weights=w)])
    d = mean - np.array([-1.0, 0.0])
    out = {k: list(weighted_quantiles(v, w, [0.16, 0.5, 0.84])) for k, v in (("w0", w0), ("wa", wa), ("wp", wp))}
    maha = float(np.sqrt(d @ np.linalg.solve(C, d)))
    out.update(z_p=float(1.0 / a_p - 1.0), mean=list(mean), cov=C.tolist(), lcdm_mahalanobis=maha,
               lcdm_sigma=float(norm.isf(np.exp(-0.5 * maha ** 2) / 2)),       # Gaussian-equivalent for two parameters
               wp_mean=float(np.average(wp, weights=w)), wp_std=float(np.sqrt(np.cov(wp, aweights=w))))
    return out


def direct_summary(name, z_p):
    c = np.load(f"{DATA}/direct_cpl/{name}.npz")
    w = c["weights"].astype(float)
    out = summary(c["w0"].astype(float), c["wa"].astype(float), w, z_p=z_p)
    out["omega_cdm"] = list(weighted_quantiles(c["omega_cdm"].astype(float), w, [0.16, 0.5, 0.84]))
    return out


def run(name, n_walkers=32, n_steps=30000, seed=0, low_z_only=False):
    post = Posterior(name, low_z_only=low_z_only)
    rng = np.random.default_rng(seed)
    start = np.r_[-0.9, -0.3, 0.67, np.average(post.theta, axis=0, weights=post.weights)]
    p0 = start + 1e-3 * rng.standard_normal((n_walkers, 8)) * np.r_[1, 1, 1, post.theta.std(0)] * 10
    sampler = emcee.EnsembleSampler(n_walkers, 8, log_posterior, args=(post,), vectorize=True)
    sampler.random_state = np.random.RandomState(seed).get_state()
    t0 = time.time()
    sampler.run_mcmc(p0, n_steps, progress=False)
    tau = sampler.get_autocorr_time(quiet=True)
    chain = sampler.get_chain(discard=int(3 * np.max(tau)), thin=max(1, int(np.max(tau) / 2)), flat=True)
    proj = summary(chain[:, 0], chain[:, 1])
    direct = direct_summary(name, proj["z_p"])
    res = dict(label=post.label, projection=proj, direct=direct, tau_max=float(np.max(tau)), n_samples=len(chain),
               seconds=time.time() - t0,
               params={k: list(np.percentile(chain[:, i], [16, 50, 84])) for i, k in enumerate(NAMES)},
               mean={k: float(chain[:, i].mean()) for i, k in enumerate(NAMES)},
               std={k: float(chain[:, i].std()) for i, k in enumerate(NAMES)})
    if post.truth:
        zp = proj["z_p"]
        res["truth"] = dict(post.truth, wp=post.truth["w0"] + zp / (1 + zp) * post.truth["wa"])
    return res


def table(results):
    """Markdown table of the projection against the direct fit (and the injected values for the mock)."""
    f = lambda q: f"${q[1]:+.3f}^{{+{q[2] - q[1]:.3f}}}_{{-{q[1] - q[0]:.3f}}}$"
    rows = ["| posterior | | projection | projection, $z < 2.5$ only | direct CPL fit | injected |", "|---|---|---|---|---|---|"]
    for name, r in results.items():
        for k in ("w0", "wa", "wp"):
            t = f"{r['truth'][k]:+.2f}" if "truth" in r and k in r["truth"] else ""
            label = {"w0": "$w_0$", "wa": "$w_a$", "wp": f"$w_p$ ($z_p$ = {r['projection']['z_p']:.2f})"}[k]
            low = f(r["lowz"][k]) if "lowz" in r and k != "wp" else ""  # w_p of the low-z run is at its own pivot
            rows.append(f"| {'`' + name + '`' if k == 'w0' else ''} | {label} | {f(r['projection'][k])} | {low} | {f(r['direct'][k])} | {t} |")
    return "\n".join(rows)


if __name__ == "__main__":
    os.makedirs(f"{DATA}/validation", exist_ok=True)
    if sys.argv[1:] == ["--table"]:
        order = ["baseline", "baseline_pantheonplus", "baseline_desdovekie", "baseline_union31", "cmb_desi", "baseline_free_growth",
                 "mock_cpl"]
        res = {n: json.load(open(f"{DATA}/validation/{n}.json")) for n in order if os.path.exists(f"{DATA}/validation/{n}.json")}
        for n, r in res.items():
            r["direct"] = direct_summary(n, r["projection"]["z_p"])
            if os.path.exists(f"{DATA}/validation/{n}_lowz.json"):
                r["lowz"] = json.load(open(f"{DATA}/validation/{n}_lowz.json"))["projection"]
        print(table(res))
        sys.exit()
    low_z = "--low-z" in sys.argv
    for name in [a for a in sys.argv[1:] if a != "--low-z"] or available():
        r = run(name, low_z_only=low_z)
        s = lambda d, k: f"{d[k][1]:+.3f} +{d[k][2] - d[k][1]:.3f} -{d[k][1] - d[k][0]:.3f}"
        print(f"{name} ({r['seconds']:.0f} s, tau {r['tau_max']:.0f}, {r['n_samples']} samples)")
        for k in ("w0", "wa", "wp"):
            print(f"   {k:3s} projection {s(r['projection'], k)}   direct {s(r['direct'], k)}")
        json.dump(r, open(f"{DATA}/validation/{name}{'_lowz' if low_z else ''}.json", "w"), indent=1)
