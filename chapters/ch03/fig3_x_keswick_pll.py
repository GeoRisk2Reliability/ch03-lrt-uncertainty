"""Figure 8 of Qi & Wang - WT vs LRT confidence intervals, Keswick CPT (1106 points).

Whittle-Matern ACF, quadratic trend, measurement noise (MLE of Table 2b),
parametrised by SoF as in MATLAB main1MLENonConsTrendCMNWMACF.m.
  - profile log-likelihoods of SoF, nu, sigma_iv and sigma_mn (the trend is
    the GLS estimate at every point);
  - the WT approximation of the log-likelihood,
        ln L_max - (ln x - ln x_hat)^2 / (2 s^2),
    s = SD of ln x from the Hessian (MATLAB PlotLogLikeWT.m);
  - 95% CIs: WT est*exp(+-2 s), LRT from the profile.
Figure: (a) SoF, (b) nu.

Run:  python fig3_x_keswick_pll.py "path\\to\\Horiz2_.txt" [--jobs N] [--recompute]
      (or set KESWICK_CPT_DATA)
"""
import os
import sys
import argparse
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
CACHE = os.path.join(OUT, "fig3_x_keswick_pll.npz")

# index in theta = [SoF, sigma_iv, sigma_mn, nu]; grid
PROFILES = {"sof": (0, np.arange(80, 320 + 1e-9, 5.0)),
            "nu": (3, np.arange(0.6, 3.0 + 1e-9, 0.05)),
            "sigma_iv": (1, np.arange(0.18, 0.38 + 1e-9, 0.005)),
            "sigma_mn": (2, np.arange(0.020, 0.040 + 1e-9, 0.0005))}


def compute(path, jobs):
    from pysitechar.datasets import read_keswick_cpt
    from pysitechar.noise_mle import fit_noise_mle, profile_loglik, wald_ci
    x, qc = read_keswick_cpt(path)
    sd = np.std(qc - np.polyval(np.polyfit(x, qc, 2), x), ddof=1)
    starts = [[50, 0.25, 0.1, 1.5], [100, sd, 0.1, 1.5], [180, sd, 0.1, 1.5]]   # MATLAB
    res = fit_noise_mle(x, None, qc, acf="matern", trend="1 + x + x^2", starts=starts,
                        gls=True, sof_param=True)
    print(res.summary(), flush=True)
    wt, s = wald_ci(res, q=2.0, d=0.001, gls=True)
    out = {"theta": res.theta, "maxll": res.loglik, "sd_log": s}
    for name, (i, g) in PROFILES.items():
        pll, th = profile_loglik(res, i, g, n_jobs=jobs, gls=True)
        out["grid_" + name], out["pll_" + name], out["th_" + name] = g, pll, th
        print("profile", name, "done", flush=True)
    np.savez(CACHE, **out)
    return out


def summarise(d):
    from pysitechar.noise_mle import lrt_ci, lrt_threshold
    t, mll, s = d["theta"], float(d["maxll"]), d["sd_log"]
    L = ["W-M MLE: SoF %.2f mm, sigma_iv %.4f, sigma_mn %.4f, nu %.4f, ln L %.2f"
         % (t[0], t[1], t[2], t[3], mll),
         "SD of ln(SoF, sigma_iv, sigma_mn, nu) (Hessian, concentrated): %s" % np.round(s, 4),
         "95%% LRT threshold: %.2f" % lrt_threshold(mll), "",
         "%-10s %24s %24s" % ("param", "WT (est*exp(+-2 SD))", "LRT")]
    for name, (i, g) in PROFILES.items():
        wt = (t[i] * np.exp(-2 * s[i]), t[i] * np.exp(2 * s[i]))
        lo, hi, (olo, ohi) = lrt_ci(d["grid_" + name], d["pll_" + name], mll)
        L.append("%-10s [%9.4g, %9.4g]    [%s%9.4g, %9.4g%s]" % (name, wt[0], wt[1],
                                                              "<" if olo else "", lo, hi,
                                                              "+" if ohi else ""))
    return "\n".join(L)


def plot(d):
    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    from pysitechar.noise_mle import lrt_threshold
    use_book_style()
    t, mll, s = d["theta"], float(d["maxll"]), d["sd_log"]
    thr = lrt_threshold(mll)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, name, i, lab in ((axs[0], "sof", 0, "SoF$_x$ (mm)"), (axs[1], "nu", 3, r"$\nu_x$")):
        g = d["grid_" + name]
        ax.plot(g, d["pll_" + name], "-k", lw=2, label="Profile log-likelihood (LRT)")
        ax.plot(g, mll - (np.log(g) - np.log(t[i])) ** 2 / 2 / s[i] ** 2, "-.", color="C3",
                label="Lognormal approximation (WT)")
        ax.axhline(thr, ls="--", color="C0", label="95% threshold")
        ax.set_ylim(mll - 8, mll + 0.5)
        ax.set_xlabel(lab)
        ax.set_ylabel("Log-likelihood")
    axs[0].legend(fontsize=8, loc="lower center")
    axs[0].set_title("(a)", loc="left")
    axs[1].set_title("(b)", loc="left")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig3_x_keswick_pll.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=os.environ.get("KESWICK_CPT_DATA"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(CACHE) and not a.recompute:
        d = dict(np.load(CACHE))
    else:
        if not a.data:
            sys.exit(__doc__)
        d = compute(a.data, a.jobs)
    txt = summarise(d)
    print(txt)
    with open(os.path.join(OUT, "fig3_x_keswick_ci.txt"), "w") as f:
        f.write(txt + "\n")
    plot(d)


if __name__ == "__main__":
    # one BLAS thread per worker process (parallel profiles)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    main()
