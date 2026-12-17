"""Geo-Risk 2023 (Qi), Figures 4-6: LRT-based prior from the right group.

Data: realisation 3 of the 500 lognormal fields of the paper (ellipsoidal
exponential ACF, lx = 10 m, lz = 2 m, sigma = 10, mu = 50; MATLAB
'Bayesian Statistical uncertainty/RF500real.xlsx', unseeded - reused).
Right group: x = 105:5:125 m, z = 1:5 m (25 points) - the paper's "group 1".

  1. MLE and 1D profile log-likelihoods of lx, lz, sigma, mu (grids of
     ProfileLLX105_5_125_Z1_1_5.xlsx sheet 2);                    Figure 4(a)
  2. marginal PDFs from the profiles (chi-square(1) x |dS/dtheta|); Figure 4(b)
  3. 2D profiles of the six parameter pairs (grids of sheet 1) and copula rho
     of each pair from the 25/50/75% LRT regions;                  Figure 5 (sigma, mu)
  4. 1000 samples of the joint prior with the paper's rho matrix
     (rho(lx,lz) = 0.5 instead of the fitted -0.98);               Figure 6
Profiles: fminsearch x2 from the MLE and three further starts, largest kept.

Run:  python georisk_prior.py [--jobs N] [--recompute]
"""
import os
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
CACHE = os.path.join(OUT, "georisk_prior.npz")
MB = r"C:\Users\MDKR2\OneDrive - Northumbria University - Production Azure AD\matlab\Bayesian Statistical uncertainty"
RF = os.path.join(OUT, "rf500_georisk.npz")
NAMES = ("lx", "lz", "sigma", "mu")
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
XBD = [80, 50, 30, 150]                     # MATLAB XBD
DZ = [0.15, 0.15, 0.14, 0.14]               # MATLAB dz
RHO_PAPER = [0.5, 0.56, 0.27, 0.35, -0.06, 0.66]   # (lx,lz) adjusted to 0.5 (author's decision)
LEVELS = (0.25, 0.5, 0.75)


def group(coor, rf, xs, real=2):
    m = np.isin(coor[:, 0], xs) & np.isin(coor[:, 1], np.arange(1, 6))
    return coor[m, 0], coor[m, 1], rf[real, m]


def load_rf():
    if not os.path.exists(RF):
        import pandas as pd
        c = pd.read_excel(os.path.join(MB, "RF500real.xlsx"), sheet_name=None, header=None)
        np.savez_compressed(RF, coor=c["Sheet1"].values.astype(float), rf=c["Sheet2"].values.astype(float))
    d = np.load(RF)
    return d["coor"], d["rf"]


def matlab_grids():
    import pandas as pd
    p1 = pd.read_excel(os.path.join(MB, "ProfileLLX105_5_125_Z1_1_5.xlsx"), sheet_name=0, header=None).values.astype(float)
    p2 = pd.read_excel(os.path.join(MB, "ProfileLLX105_5_125_Z1_1_5.xlsx"), sheet_name=1, header=None).values.astype(float)
    one = {}
    for k in range(4):
        g, y = p2[:, k * 5 + k], p2[:, k * 5 + 4]
        ok = ~np.isnan(g)
        one[k] = (g[ok], y[ok])
    two = {}
    for b, (i, j) in enumerate(PAIRS):
        v1, v2, y = p1[:, 5 * b + i], p1[:, 5 * b + j], p1[:, 5 * b + 4]
        ok = ~np.isnan(v1)
        two[(i, j)] = (v1[ok], v2[ok], y[ok])
    return one, two


def _prof(args):
    from pysitechar.noise_mle import _minimise_with_fixed
    from pysitechar.mle import neg_log_likelihood, trend_matrix
    from pysitechar.random_field import lags
    x, z, y, theta_hat, fixed = args
    dx, dz = lags(x, z)
    X = trend_matrix(x, z, "1")

    def f(t):
        return neg_log_likelihood(t, y, dx, dz, X)
    starts = [theta_hat, [10.0, 2.0, 10.0, 50.0], [2.0, 0.5, 6.0, 53.0], [30.0, 5.0, 12.0, 50.0]]
    best = np.inf
    for s in starts:
        _, fv = _minimise_with_fixed(f, s, fixed, 2)
        best = min(best, fv)
    return -best


def compute(jobs):
    from multiprocessing import Pool
    from pysitechar.mle import fit_mle
    coor, rf = load_rf()
    x, z, y = group(coor, rf, np.arange(105, 126, 5))
    r = fit_mle(x, z, y)
    one, two = matlab_grids()
    tasks, keys = [], []
    for k, (g, _) in one.items():
        for v in g:
            tasks.append((x, z, y, r.theta, {k: v}))
            keys.append(("1d", k))
    for (i, j), (v1, v2, _) in two.items():
        for a, b in zip(v1, v2):
            tasks.append((x, z, y, r.theta, {i: a, j: b}))
            keys.append(("2d", (i, j)))
    with Pool(jobs) as pool:
        pll = pool.map(_prof, tasks, chunksize=20)
    out = {"theta": r.theta, "maxll": -r.nll, "hessian": r.hessian}
    for k in range(4):
        out["g1_%d" % k] = one[k][0]
        out["p1_%d" % k] = np.array([p for kk, p in zip(keys, pll) if kk == ("1d", k)])
        out["m1_%d" % k] = one[k][1]
    for (i, j) in PAIRS:
        v1, v2, ym = two[(i, j)]
        out["g2_%d%d_a" % (i, j)], out["g2_%d%d_b" % (i, j)] = v1, v2
        out["p2_%d%d" % (i, j)] = np.array([p for kk, p in zip(keys, pll) if kk == ("2d", (i, j))])
        out["m2_%d%d" % (i, j)] = ym
    np.savez(CACHE, **out)
    return out


def marginals(d, source="p1"):
    from pysitechar.lrt_prior import marginal_from_profile
    th, mll = d["theta"], float(d["maxll"])
    return [marginal_from_profile(d["g1_%d" % k], d["%s_%d" % (source, k)], th[k], mll, DZ[k], XBD[k],
                                  NAMES[k]) for k in range(4)]


def u_regions(d, margs, i, j, source="p2"):
    """LRT region boundaries (25/50/75%) of pair (i, j) transformed to (U_i, U_j);
    closed downwards as in MATLAB (points (U1_first, -20), (U1_last, -20))."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import chi2
    v1, v2 = d["g2_%d%d_a" % (i, j)], d["g2_%d%d_b" % (i, j)]
    p = d["%s_%d%d" % (source, i, j)]
    n1, n2 = len(np.unique(v1)), len(np.unique(v2))
    A, Bm, P = (v.reshape(n1, n2) for v in (v1, v2, p))
    mll = float(d["maxll"])
    polys = []
    for cl in LEVELS:
        cs = plt.contour(A, Bm, P, levels=[mll - chi2.ppf(cl, 2) / 2])
        seg = max(cs.allsegs[0], key=len)
        plt.close("all")
        u1 = margs[i].cdf_at(seg[:, 0])
        u2 = margs[j].cdf_at(seg[:, 1])
        ok = ~np.isnan(u1) & ~np.isnan(u2)
        poly = np.column_stack([u1[ok], u2[ok]])
        poly = np.vstack([[poly[0, 0], -20], poly, [poly[-1, 0], -20]])
        polys.append(poly)
    return polys


def main(jobs, recompute):
    os.makedirs(OUT, exist_ok=True)
    d = dict(np.load(CACHE)) if (os.path.exists(CACHE) and not recompute) else compute(jobs)
    from pysitechar.lrt_prior import copula_rho_fit, LRTPrior, rho_matrix
    th, mll = d["theta"], float(d["maxll"])
    L = ["Right group MLE: lx %.4f, lz %.4f, sigma %.4f, mu %.4f, ln L %.6f (MATLAB 17.699527)"
         % (*th, mll), "", "1D profiles, Python - MATLAB (same grid points):"]
    for k in range(4):
        diff = d["p1_%d" % k] - d["m1_%d" % k]
        L.append("  %-6s n=%3d  max %+.4f  min %+.4f  median %+.1e" % (NAMES[k], len(diff), diff.max(), diff.min(),
                                                                     np.median(diff)))
    L.append("2D profiles, Python - MATLAB:")
    for (i, j) in PAIRS:
        diff = d["p2_%d%d" % (i, j)] - d["m2_%d%d" % (i, j)]
        L.append("  (%s, %s) n=%4d  max %+.4f  min %+.4f  median %+.1e"
                 % (NAMES[i], NAMES[j], len(diff), diff.max(), diff.min(), np.median(diff)))
    margs = marginals(d)
    L += ["", "Marginal prior moments (Python profiles; MATLAB Moment.xlsx 4.4955/15.0045, "
          "0.8449/1.1595, 6.6353/1.8365, 53.4046/6.2442):"]
    for m in margs:
        L.append("  %-6s mean %.4f  var %.4f" % (m.name, m.mean, m.var))
    rho_fit = {}
    L += ["", "Copula rho from the 25/50/75% LRT regions (MATLAB DesirableRho: -0.98 0.56 0.27 0.35 -0.06 0.66):"]
    for (i, j) in PAIRS:
        best, rhos, ints, rmse = copula_rho_fit(u_regions(d, margs, i, j), LEVELS)
        rho_fit["%d%d" % (i, j)] = {"rho": float(best), "rhos": rhos.tolist(), "ints": ints.tolist(),
                                    "rmse": rmse.tolist()}
        L.append("  (%s, %s): rho = %.2f  (RMSE %.3f)" % (NAMES[i], NAMES[j], best, rmse.min()))
    R = rho_matrix(RHO_PAPER)
    prior = LRTPrior(margs, R)
    rng = np.random.default_rng(2023)
    samples, _ = prior.sample(1000, rng)
    L += ["", "Prior with the paper's rho %s: 1000 samples, mean %s" % (RHO_PAPER, np.round(np.nanmean(samples, 0), 3))]
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(OUT, "georisk_prior.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, "georisk_rho_fit.json"), "w") as f:
        json.dump(rho_fit, f)
    np.savez(os.path.join(OUT, "georisk_prior_samples.npz"), samples=samples,
             **{"z_%d" % k: m.z for k, m in enumerate(margs)},
             **{"pdf_%d" % k: m.pdf for k, m in enumerate(margs)})
    plot(d, margs, rho_fit, samples)


def plot(d, margs, rho_fit, samples):
    import matplotlib.pyplot as plt
    from scipy.stats import chi2
    from pysitechar.plotting import use_book_style, save
    use_book_style()
    mll = float(d["maxll"])
    lab = [r"$l_x$ (m)", r"$l_z$ (m)", r"$\sigma$", r"$\mu$"]
    # Figure 4: profiles (lx, lz) and marginal PDFs
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for k, c in ((0, "C0"), (1, "C3")):
        axs[0].plot(d["g1_%d" % k], d["p1_%d" % k], "-", color=c, label=lab[k])
        axs[1].plot(margs[k].z, margs[k].pdf, "-", color=c, label=lab[k])
    axs[0].axhline(mll - chi2.ppf(0.95, 1) / 2, ls="--", color="0.4", lw=1, label="95% threshold")
    axs[0].set_xlim(0, 15)
    axs[0].set_ylim(mll - 6, mll + 0.5)
    axs[0].set_xlabel("Autocorrelation distance (m)")
    axs[0].set_ylabel("Profile log-likelihood")
    axs[0].legend(fontsize=8)
    axs[0].set_title("(a) profile log-likelihood", loc="left", fontsize=10)
    axs[1].set_xlim(0, 15)
    axs[1].set_xlabel("Autocorrelation distance (m)")
    axs[1].set_ylabel("PDF")
    axs[1].legend(fontsize=8)
    axs[1].set_title("(b) marginal PDF", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "georisk_fig4_pll_pdf.png"))
    # Figure 5: integrals for (sigma, mu)
    rf = rho_fit["23"]
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ints = np.array(rf["ints"])
    for k, (cl, ls) in enumerate(zip(LEVELS, ("-", "--", ":"))):
        ax.plot(rf["rhos"], ints[:, k], ls, color="C0", label="integral over %d%% LRT region" % (cl * 100))
        ax.axhline(cl, color="0.7", lw=0.8)
    ax.plot(rf["rhos"], rf["rmse"], "-k", label="RMSE")
    ax.axvline(rf["rho"], color="C3", ls="-.", lw=1, label=r"optimal $\rho$ = %.2f" % rf["rho"])
    ax.set_xlabel(r"Correlation coefficient $\rho$ of ($\sigma$, $\mu$)")
    ax.set_ylabel("Integral of joint PDF / RMSE")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "georisk_fig5_rho.png"))
    # Figure 6: prior samples with LRT regions
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (i, j) in zip(axs, ((0, 1), (2, 3))):
        ax.plot(samples[:, i], samples[:, j], "x", color="0.75", ms=3, zorder=1, label="prior samples")
        v1, v2 = d["g2_%d%d_a" % (i, j)], d["g2_%d%d_b" % (i, j)]
        n1, n2 = len(np.unique(v1)), len(np.unique(v2))
        P = d["p2_%d%d" % (i, j)].reshape(n1, n2)
        # contours drawn on top of the samples
        cs = ax.contour(v1.reshape(n1, n2), v2.reshape(n1, n2), P,
                        levels=sorted(mll - chi2.ppf(np.array([0.95, 0.75, 0.5, 0.25]), 2) / 2),
                        colors=["C3", "C1", "C2", "C0"], linewidths=2.0, zorder=5)
        for k, (lv, col, pct) in enumerate(zip(sorted(mll - chi2.ppf(np.array([0.95, 0.75, 0.5, 0.25]), 2) / 2),
                                               ["C3", "C1", "C2", "C0"], (95, 75, 50, 25))):
            ax.plot([], [], "-", color=col, lw=2, label="%d%% LRT region" % pct)
        ax.set_xlabel(lab[i])
        ax.set_ylabel(lab[j])
    axs[0].set_xlim(0, 20)
    axs[0].set_ylim(0, 5)
    axs[0].set_title(r"(a) ($l_x$, $l_z$)", loc="left", fontsize=10)
    axs[1].set_title(r"(b) ($\sigma$, $\mu$)", loc="left", fontsize=10)
    axs[0].legend(fontsize=8, loc="upper right")
    axs[1].set_xlim(3, 15)
    axs[1].set_ylim(40, 66)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "georisk_fig6_prior_samples.png"))


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    main(a.jobs, a.recompute)
