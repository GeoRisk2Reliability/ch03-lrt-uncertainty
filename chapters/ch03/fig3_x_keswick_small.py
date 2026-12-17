"""Figure 11 of Qi & Wang - LRT and WT CIs of SoF from few data (Keswick CPT).

The first 100 readings (domain 495 mm) and the first 125 readings (620 mm);
W-M ACF, quadratic trend, measurement noise (MATLAB
main1MLENonConsTrendCMNWMACF.m with data(1:100) / data(1:125);
PlotLogLikeWT.m).  Does the 95% CI cover SoF = 186 mm, the estimate from all
1106 readings?

Run:  python fig3_x_keswick_small.py "path\\to\\Horiz2_.txt" [--jobs N] [--recompute]
      (or set KESWICK_CPT_DATA)
"""
import os
import sys
import argparse
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
CACHE = os.path.join(OUT, "fig3_x_keswick_small.npz")
CASES = (100, 125)
SOF_ALL = 185.7                         # all 1106 readings (Table 2b)
GRID = np.unique(np.r_[np.arange(20, 200, 2.5), np.arange(200, 1000 + 1e-9, 10)])


def compute(path, jobs):
    from pysitechar.datasets import read_keswick_cpt
    from pysitechar.noise_mle import fit_noise_mle, profile_loglik, wald_ci
    x, qc = read_keswick_cpt(path)
    out = {"grid": GRID}
    for n in CASES:
        xs, qs = x[:n], qc[:n]
        sd = np.std(qs - np.polyval(np.polyfit(xs, qs, 2), xs), ddof=1)
        starts = [[50, 0.25, 0.1, 1.5], [100, sd, 0.1, 1.5], [180, sd, 0.1, 1.5]]
        res = fit_noise_mle(xs, None, qs, acf="matern", trend="1 + x + x^2", starts=starts,
                            gls=True, sof_param=True)
        print(n, "points:", res.summary(), flush=True)
        _, s = wald_ci(res, q=2.0, d=0.001, gls=True)
        # extra starts: the likelihood of few data can be multimodal in nu
        t = res.theta[:4]
        extra = [[t[0], t[1], t[2], 0.8], [t[0], t[1], t[2], 3.0], [t[0], t[1], t[2], 10.0]]
        pll, th = profile_loglik(res, 0, GRID, starts=extra, n_jobs=jobs, gls=True)
        out["theta_%d" % n], out["maxll_%d" % n], out["sd_log_%d" % n] = res.theta, res.loglik, s
        out["pll_%d" % n], out["th_%d" % n] = pll, th
    np.savez(CACHE, **out)
    return out


def summarise(d):
    from pysitechar.noise_mle import lrt_ci
    L = []
    for n in CASES:
        t, mll, s = d["theta_%d" % n], float(d["maxll_%d" % n]), d["sd_log_%d" % n]
        pll = d["pll_%d" % n]
        mll = max(mll, pll.max())           # the profile may find a higher maximum
        lo, hi, (olo, ohi) = lrt_ci(d["grid"], pll, mll)
        wt = (t[0] * np.exp(-2 * s[0]), t[0] * np.exp(2 * s[0]))
        L.append("%d points (domain %d mm): SoF %.1f mm, nu %.3f, ln L %.2f, SD ln SoF %.4f"
                 % (n, 5 * n - 5, t[0], t[3], float(d["maxll_%d" % n]), s[0]))
        L.append("   WT  95%% CI [%.1f, %.1f] mm  covers %.0f: %s"
                 % (wt[0], wt[1], SOF_ALL, wt[0] <= SOF_ALL <= wt[1]))
        L.append("   LRT 95%% CI [%s%.1f, %.1f%s] mm  covers %.0f: %s"
                 % ("<" if olo else "", lo, hi, "+" if ohi else "", SOF_ALL, lo <= SOF_ALL <= hi))
    return "\n".join(L)


def plot(d):
    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    from pysitechar.noise_mle import lrt_threshold
    use_book_style()
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    g = d["grid"]
    for ax, n, lab in zip(axs, CASES, ("(a) 100 points", "(b) 125 points")):
        t, s = d["theta_%d" % n], d["sd_log_%d" % n]
        mll = max(float(d["maxll_%d" % n]), d["pll_%d" % n].max())
        ax.plot(g, d["pll_%d" % n], "-k", lw=2, label="Profile log-likelihood (LRT)")
        ax.plot(g, mll - (np.log(g) - np.log(t[0])) ** 2 / 2 / s[0] ** 2, "-.", color="C3",
                label="Lognormal approximation (WT)")
        ax.axhline(lrt_threshold(mll), ls="--", color="C0", label="95% threshold")
        ax.axvline(SOF_ALL, ls=":", color="0.3", label="SoF from 1106 points")
        ax.set_xlim(0, 400)
        ax.set_ylim(mll - 6, mll + 0.5)
        ax.set_xlabel("SoF$_x$ (mm)")
        ax.set_ylabel("Log-likelihood")
        ax.set_title(lab, loc="left", fontsize=10)
    axs[0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig3_x_keswick_small.png"))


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
    with open(os.path.join(OUT, "fig3_x_keswick_small.txt"), "w") as f:
        f.write(txt + "\n")
    plot(d)


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    main()
