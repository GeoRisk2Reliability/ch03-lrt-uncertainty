"""Geo-Risk 2023 (Qi), Figures 1-3 and 7: MLE, uniform-prior and LRT-prior Bayesian estimates.

Data: realisation 3 (see georisk_prior.py).  Left group x = 5:5:25 m
(paper "group 2"), right group x = 105:5:125 m ("group 1"), z = 1:5 m.
  Figure 1: the two groups of data;
  Figure 2: MLE and 95% WT regions of (lx, lz) and (sigma, mu), both groups;
  Figure 3: MCMC with independent uniform priors on (0, 80) x (0, 50) x (0, 30)
            x (0, 150) (MATLAB BayUpd2D.m: random walk, proposal covariance
            0.2 x range^2/12, 200 000 samples after 20 000 burn-in), both groups;
  Figure 7: MCMC for the left group with the LRT-based prior built from the right
            group (georisk_prior.py; MATLAB BayUpd2DLRTPrior.m: start at the prior
            means, proposal covariance 5 x prior covariance).
95% regions: *marginal* regions (author's decision, 30 Sep 2026): Gaussian in
[ln lx, ln lz, ln sigma, mu] with the inverse Hessian (MLE) or the sample
covariance (MCMC), 2D block of the covariance.  The MATLAB chains were
unseeded; Python uses fixed seeds and is compared statistically with the
stored chains (Chain_Real_*.xlsx).

Run:  python georisk_mcmc.py [--recompute]   (after georisk_prior.py)
"""
import os
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
TRUE = np.array([10.0, 2.0, 10.0, 50.0])
WID = np.array([80.0, 50.0, 30.0, 150.0])
GROUPS = {"left": np.arange(5, 26, 5.0), "right": np.arange(105, 126, 5.0)}
RHO_PAPER = [0.5, 0.56, 0.27, 0.35, -0.06, 0.66]


def nll_fun(x, z, y):
    from pysitechar.mle import neg_log_likelihood, trend_matrix
    from pysitechar.random_field import lags
    dx, dz = lags(x, z)
    X = trend_matrix(x, z, "1")
    return lambda t: neg_log_likelihood(t, y, dx, dz, X)


def data():
    d = np.load(os.path.join(OUT, "rf500_georisk.npz"))
    coor, rf = d["coor"], d["rf"]
    out = {}
    for g, xs in GROUPS.items():
        m = np.isin(coor[:, 0], xs) & np.isin(coor[:, 1], np.arange(1, 6))
        out[g] = (coor[m, 0], coor[m, 1], rf[2, m])
    return out


def run_chain(args):
    import warnings
    warnings.filterwarnings("ignore")
    from pysitechar.lrt_prior import metropolis, LRTPrior, rho_matrix, Marginal
    kind, g, seed = args
    x, z, y = data()[g]
    nll = nll_fun(x, z, y)
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return metropolis(lambda t: -nll(t), WID / 2, 0.2 * np.diag(WID ** 2 / 12), 200000, 20000, rng,
                          bounds=(np.zeros(4), WID))
    p = np.load(os.path.join(OUT, "georisk_prior_samples.npz"))
    margs = [Marginal(p["z_%d" % k], p["pdf_%d" % k]) for k in range(4)]
    R = rho_matrix(RHO_PAPER)
    prior = LRTPrior(margs, R)
    mean = np.array([m.mean for m in margs])
    sd = np.sqrt([m.var for m in margs])
    cov = 5 * (R * np.outer(sd, sd))
    return metropolis(lambda t: -nll(t) + prior.logpdf(t), mean, cov, 200000, 20000, rng)


def summary(ch):
    T = np.column_stack([np.log(ch[:, :3]), ch[:, 3]])
    from pysitechar.lrt_prior import region_2d
    x, y = region_2d(ch, i=0, j=1)
    s, m = region_2d(ch, i=2, j=3, log=(True, False))
    return {"mean": ch.mean(0).tolist(), "sd": ch.std(0).tolist(),
            "lx_range": [float(x.min()), float(x.max())], "lz_range": [float(y.min()), float(y.max())],
            "sigma_range": [float(s.min()), float(s.max())], "mu_range": [float(m.min()), float(m.max())]}


def main(recompute):
    import warnings
    warnings.filterwarnings("ignore")
    from pysitechar.mle import fit_mle
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, "georisk_chains.npz")
    if os.path.exists(cache) and not recompute:
        c = dict(np.load(cache))
    else:
        from multiprocessing import Pool
        jobs = [("uniform", "left", 11), ("uniform", "right", 12), ("lrt", "left", 13)]
        with Pool(3) as pool:
            res = pool.map(run_chain, jobs)
        c = {}
        for (k, g, _), (ch, lp, ar) in zip(jobs, res):
            c["%s_%s" % (k, g)] = ch
            c["ar_%s_%s" % (k, g)] = ar
        np.savez_compressed(cache, **c)
    mat = np.load(os.path.join(OUT, "georisk_matlab_chains.npz"))
    matc = {"uniform_left": mat["uni_left_Sheet1"][:, :4], "uniform_right": mat["uni_right_Sheet1"][:, :4],
            "lrt_left": mat["lrt_Sheet1"][:, :4]}
    dd = data()
    mle = {}
    L = ["MLE (lx, lz, sigma, mu) and marginal 95% WT regions:"]
    for g in ("right", "left"):
        r = fit_mle(*dd[g])
        mu = np.r_[np.log(r.theta[:3]), r.theta[3]]
        C = np.linalg.inv(r.hessian)
        from pysitechar.lrt_prior import region_2d
        x, y = region_2d(mu, C, 0, 1)
        s, m = region_2d(mu, C, 2, 3, log=(True, False))
        mle[g] = {"theta": r.theta.tolist(), "mu": mu, "C": C, "lx_range": [x.min(), x.max()],
                  "lz_range": [y.min(), y.max()], "sigma_range": [s.min(), s.max()], "mu_range": [m.min(), m.max()]}
        L.append("  %-5s %s  lx [%.1f, %.1f] lz [%.2f, %.2f] sigma [%.1f, %.1f] mu [%.1f, %.1f]"
                 % (g, np.round(r.theta, 3), x.min(), x.max(), y.min(), y.max(), s.min(), s.max(), m.min(), m.max()))
    L += ["", "MCMC: Python (seeded) vs MATLAB stored chain (200 000 samples each)"]
    summ = {}
    for k in ("uniform_right", "uniform_left", "lrt_left"):
        p, mm = summary(c[k]), summary(matc[k])
        summ[k] = {"python": p, "matlab": mm, "acceptance": float(c["ar_" + k])}
        L.append("  %s (acceptance %.2f)" % (k, c["ar_" + k]))
        for lab, key in (("mean", "mean"), ("sd", "sd")):
            L.append("     %-5s python %s | MATLAB %s" % (lab, np.round(p[key], 2), np.round(mm[key], 2)))
        for key in ("lx_range", "lz_range", "sigma_range", "mu_range"):
            L.append("     %-12s python [%.2f, %.2f] | MATLAB [%.2f, %.2f]" % (key, *p[key], *mm[key]))
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(OUT, "georisk_mcmc.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, "georisk_mcmc.json"), "w") as f:
        json.dump(summ, f, indent=1)
    plot(dd, mle, c)


def plot(dd, mle, c):
    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    from pysitechar.lrt_prior import region_2d
    use_book_style()
    # Figure 1: data
    fig, ax = plt.subplots(figsize=(8, 3))
    for g, col in (("left", "C0"), ("right", "C3")):
        x, z, y = dd[g]
        sc = ax.scatter(x, z, c=y, cmap="viridis", vmin=20, vmax=65, s=60, edgecolors=col)
    ax.invert_yaxis()
    ax.set_xlabel("x (m)")
    ax.set_ylabel("Depth z (m)")
    ax.text(15, 0.3, "left group", ha="center", color="C0")
    ax.text(115, 0.3, "right group", ha="center", color="C3")
    fig.colorbar(sc, ax=ax, label=r"$s_u$ (kPa)")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "georisk_fig1_data.png"))

    def panel(axs, center_cov=None, chain=None, title=""):
        for ax, (i, j, lg, lim) in zip(axs, ((0, 1, (True, True), (0, 150, 0, 40)),
                                             (2, 3, (True, False), (0, 40, 0, 100)))):
            if chain is not None:
                ax.plot(chain[::200, i], chain[::200, j], "x", color="0.7", ms=3, label="MCMC samples")
                xr, yr = region_2d(chain, i=i, j=j, log=lg)
                cen = chain.mean(0)
            else:
                mu, C = center_cov
                xr, yr = region_2d(mu, C, i, j, log=lg)
                cen = np.r_[np.exp(mu[:3]), mu[3]]
            ax.plot(xr, yr, "--", color="C0", lw=1.8, label="95% region")
            ax.plot(cen[i], cen[j], "+", color="C0", ms=9, mew=2, label="estimate")
            ax.plot(TRUE[i], TRUE[j], "x", color="C3", ms=9, mew=2, label="true value")
            ax.set_xlim(lim[0], lim[1])
            ax.set_ylim(lim[2], lim[3])
            ax.set_xlabel([r"$l_x$ (m)", r"$l_z$ (m)", r"$\sigma$", r"$\mu$"][i])
            ax.set_ylabel([r"$l_x$ (m)", r"$l_z$ (m)", r"$\sigma$", r"$\mu$"][j])
        axs[0].set_title(title, loc="left", fontsize=10)
        axs[0].legend(fontsize=7, loc="upper right")

    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    for row, g in enumerate(("right", "left")):
        panel(axs[row], center_cov=(mle[g]["mu"], mle[g]["C"]),
              title="(%s) MLE, %s group" % ("ab"[row], g))
    fig.tight_layout()
    save(fig, os.path.join(OUT, "georisk_fig2_mle.png"))
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    for row, g in enumerate(("right", "left")):
        panel(axs[row], chain=c["uniform_%s" % g], title="(%s) uniform prior, %s group" % ("ab"[row], g))
    fig.tight_layout()
    save(fig, os.path.join(OUT, "georisk_fig3_uniform.png"))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    panel(axs, chain=c["lrt_left"], title="left group updated, LRT-based prior")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "georisk_fig7_lrt_posterior.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    main(ap.parse_args().recompute)
