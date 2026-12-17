"""Figure 3 of Qi & Wang - profile log-likelihoods and CIs/CRs of the James Bay su data.

Single exponential ACF, constant mean, measurement noise (MLE of Table 1b).
Profiles as in MATLAB main3MLEmethodConsTrend.m / main3MLEmethodConsTrend2.m
(same grids; each grid point: fminsearch x2 from the MLE of the free
parameters):
  (a) PLL vs SoF (= 2 l), with the optimal sigma_iv and sigma_mn
  (b) PLL vs sigma_iv
  (c) contours of PLL over (SoF, sigma_iv)
  (d) contours of PLL over (sigma_mn, mu)
The 95% LRT CIs (1D profiles) and CRs (2D profiles) are compared with the
Wald-test (WT) CIs/CRs.

Run:  python fig3_x_james_bay_pll.py "path\\to\\James Bay Field Vane data.xlsx" [--jobs N]
      (or set JAMES_BAY_DATA)
"""
import os
import sys
import argparse
import numpy as np
from scipy.stats import chi2

from pysitechar.datasets import read_james_bay
from pysitechar.noise_mle import (fit_noise_mle, profile_loglik, lrt_ci, lrt_threshold,
                                  wald_ci)
from pysitechar.mle import hessian_log

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
CACHE = os.path.join(OUT, "fig3_x_james_bay_pll.npz")


def grids(t):
    """Grids of main3MLEmethodConsTrend2.m (t = [l, sigma_iv, sigma_mn, mu])."""
    lx = np.arange(t[0] - 25, t[0] + 600 + 1e-9, 2)
    LX = np.unique(np.r_[np.arange(1, 11) / 10, lx[lx > 0]])
    s = np.arange(t[1] - 3, t[1] + 4 + 1e-9, 0.15)
    SIGMA = np.unique(np.r_[np.arange(1, 11) / 10, s[s > 0]])
    sm = np.arange(t[2] - 2, t[2] + 4 + 1e-9, 0.25)
    SIGMAMN = np.unique(np.r_[np.arange(2, 11) / 10, sm[sm > 0]])
    MEAN = np.arange(t[3] - 3, t[3] + 3.5 + 1e-9, 0.25)
    return LX, SIGMA, SIGMAMN, MEAN


def compute(path, jobs):
    x, y, su = read_james_bay(path)
    res = fit_noise_mle(x, y, su, acf="exponential", trend="1")
    t = res.theta
    LX, SIGMA, SIGMAMN, MEAN = grids(t)
    out = {"theta": t, "maxll": res.loglik, "LX": LX, "SIGMA": SIGMA, "SIGMAMN": SIGMAMN,
           "MEAN": MEAN}
    print("MLE", t, "ln L", res.loglik)
    out["pll_l"], out["th_l"] = profile_loglik(res, 0, LX, n_jobs=jobs)
    out["pll_s"], out["th_s"] = profile_loglik(res, 1, SIGMA, n_jobs=jobs)
    # sigma_mn: best of 4 starting points, as in MATLAB (PLL5A-D)
    extra = [[t[0] / 2, t[1] / 2, t[2], t[3]], [t[0] / 2, t[1] / 3, t[2], t[3]],
             [t[0] / 4, t[1] / 2, t[2], t[3]]]
    out["pll_mn"], out["th_mn"] = profile_loglik(res, 2, SIGMAMN, starts=extra, n_jobs=jobs)
    out["pll_mu"], out["th_mu"] = profile_loglik(res, 3, MEAN, n_jobs=jobs)
    print("1D profiles done; 2D profiles (%d + %d points) ..." % (len(LX) * len(SIGMA),
                                                                  len(SIGMAMN) * len(MEAN)))
    out["pll_ls"], out["th_ls"] = profile_loglik(res, (0, 1), (LX, SIGMA), n_jobs=jobs)
    # The likelihood over (l, sigma_iv) is multimodal at fixed (sigma_mn, mu)
    # (l -> 0, l ~ MLE, l -> large).  Besides the MLE (MATLAB), start also from
    # a small and a large l so that the profile is the true maximum
    # (see VERIFICATION_ch03.md, V3.2).
    extra_mm = [[t[0] / 10, t[1], t[2], t[3]], [t[0] * 10, t[1], t[2], t[3]]]
    out["pll_mm"], out["th_mm"] = profile_loglik(res, (2, 3), (SIGMAMN, MEAN), starts=extra_mm,
                                                 n_jobs=jobs)
    H = hessian_log(res.fun, t, 0.01, n_log=3)
    out["hessian_log"] = H
    np.savez(CACHE, **out)
    return out


WT_REGION = "marginal"   # or "conditional" (manuscript: Hessian block, others fixed at the MLE)


def wald_region(theta, H, i, j, log_i, log_j, level=0.95, n=400, kind=None):
    """Boundary of the 2D WT confidence region (ellipse in ln or linear scale).

    kind = "marginal": covariance = block of inv(H) - the other parameters
    vary, consistent with the profile likelihood (LRT) and with the 1D WT CIs.
    kind = "conditional": covariance = inv(block of H) - the other parameters
    fixed at the MLE (MATLAB plotCRLogNormlized.m, manuscript Fig. 3c, d);
    narrower.
    """
    kind = kind or WT_REGION
    if kind == "marginal":
        C = np.linalg.inv(H)[np.ix_([i, j], [i, j])]
    else:
        C = np.linalg.inv(H[np.ix_([i, j], [i, j])])
    r = np.sqrt(chi2.ppf(level, 2))
    a = np.linspace(0, 2 * np.pi, n)
    L = np.linalg.cholesky(C)
    e = (L @ np.vstack([np.cos(a), np.sin(a)])) * r
    c = np.array([np.log(theta[i]) if log_i else theta[i], np.log(theta[j]) if log_j else theta[j]])
    p = e + c[:, None]
    return (np.exp(p[0]) if log_i else p[0]), (np.exp(p[1]) if log_j else p[1])


def summarise(d):
    t, mll = d["theta"], float(d["maxll"])
    H = d["hessian_log"]
    sd = np.sqrt(np.diag(np.linalg.inv(H)))
    lines = ["MLE: l = %.4f (SoF %.2f m), sigma_iv = %.4f, sigma_mn = %.4f, mu = %.4f, ln L = %.4f"
             % (t[0], 2 * t[0], t[1], t[2], t[3], mll),
             "95%% thresholds: 1 parameter %.2f, 2 parameters %.2f"
             % (lrt_threshold(mll, dof=1), lrt_threshold(mll, dof=2)), "",
             "%-10s %28s %28s" % ("param", "WT CI (est*exp(+-2 SD))", "LRT CI (95%)")]
    rows = [("SoF (m)", 0, d["LX"], d["pll_l"], 2.0),
            ("sigma_iv", 1, d["SIGMA"], d["pll_s"], 1.0),
            ("sigma_mn", 2, d["SIGMAMN"], d["pll_mn"], 1.0),
            ("mu", 3, d["MEAN"], d["pll_mu"], 1.0)]
    for name, i, g, p, f in rows:
        if i < 3:
            wt = (f * t[i] * np.exp(-2 * sd[i]), f * t[i] * np.exp(2 * sd[i]))
        else:
            wt = (t[i] - 2 * sd[i], t[i] + 2 * sd[i])
        lo, hi, (olo, ohi) = lrt_ci(g, p, mll)
        lrt = "[%s%.2f, %.2f%s]" % ("<=" if olo else "", f * lo, f * hi, "+ (open)" if ohi else "")
        lines.append("%-10s [%8.2f, %8.2f]            %s" % (name, wt[0], wt[1], lrt))
    return "\n".join(lines)


def plot(d):
    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    use_book_style()
    t, mll, H = d["theta"], float(d["maxll"]), d["hessian_log"]
    thr1, thr2 = lrt_threshold(mll, dof=1), lrt_threshold(mll, dof=2)
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    # (a)
    ax = axs[0, 0]
    sof = 2 * d["LX"]
    ax.plot(sof, d["pll_l"], "-k", lw=1.5, label="Profile log-likelihood")
    ax.axhline(thr1, ls="--", color="C0", label="95%% threshold (%.2f)" % thr1)
    ax.set_xlim(0, 830)
    ax.set_ylim(mll - 2.2, mll + 0.3)
    ax.set_xlabel("SoF$_x$ (m)")
    ax.set_ylabel("Profile log-likelihood")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("(a)", loc="left")
    # (b)
    ax = axs[0, 1]
    ax.plot(d["SIGMA"], d["pll_s"], "-k", lw=1.5)
    ax.axhline(thr1, ls="--", color="C0")
    lo, hi, _ = lrt_ci(d["SIGMA"], d["pll_s"], mll)
    ax.annotate("", xy=(0, thr1 - 0.6), xytext=(hi, thr1 - 0.6),
                arrowprops=dict(arrowstyle="<->", color="C0"))
    ax.text(hi / 2, thr1 - 0.55, r"95%% CI of $\sigma_{IV}$: [0, %.1f] kPa" % hi, color="C0",
            ha="center", va="bottom", fontsize=8)
    ax.axvline(hi, ymax=0.62, ls="--", color="C0", lw=0.8)
    ax.set_xlim(0, 8)
    ax.set_xlabel(r"$\sigma_{IV}$ (kPa)")
    ax.set_ylabel("Profile log-likelihood")
    ax.set_title("(b)", loc="left")
    # contour levels as in the manuscript (MATLAB contourPLL.m): max - 1, max - 1.92
    # (1D 95% threshold), max - 3 (= 2D 95% threshold, -105.77), max - 4, ...
    lev = np.sort(np.r_[mll - np.arange(3, 11), mll - 1.92, mll - 1])
    fmt = {v: "%.2f" % v for v in lev}

    def labels_at(cs, xpos=None, ypos=None):
        """One label per contour level, at the vertex nearest to x = xpos (or y = ypos)."""
        pts = []
        for segs in cs.allsegs:
            best = None
            for s in segs:
                if len(s) < 5:
                    continue
                k = np.argmin(np.abs(s[:, 0] - xpos)) if xpos is not None else np.argmin(np.abs(s[:, 1] - ypos))
                dist = abs(s[k, 0] - xpos) if xpos is not None else abs(s[k, 1] - ypos)
                if best is None or dist < best[0]:
                    best = (dist, tuple(s[k]))
            if best is not None:
                pts.append(best[1])
        return pts
    # (c)
    ax = axs[1, 0]
    S, G = np.meshgrid(2 * d["LX"], d["SIGMA"])
    cs = ax.contour(S, G, d["pll_ls"], levels=lev, colors="0.45", linewidths=0.7, linestyles="solid")
    ax.clabel(cs, fmt=fmt, fontsize=7, inline=True, manual=labels_at(cs, xpos=620))
    ax.contour(S, G, d["pll_ls"], levels=[thr2], colors="k", linewidths=1.8, linestyles="solid")
    wx, wy = wald_region(t, H, 0, 1, True, True)
    ax.plot(2 * wx, wy, "--", color="C0", lw=1.8, label="95% CR, WT")
    ax.plot([], [], "-k", lw=1.8, label="95%% CR, LRT (%.2f)" % thr2)
    ax.plot(2 * t[0], t[1], "x", color="C3", ms=8, label="MLE")
    ax.set_xlim(0, 830)
    ax.set_xlabel("SoF$_x$ (m)")
    ax.set_ylabel(r"$\sigma_{IV}$ (kPa)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("(c)", loc="left")
    # (d)
    ax = axs[1, 1]
    M, U = np.meshgrid(d["SIGMAMN"], d["MEAN"])
    cs = ax.contour(M, U, d["pll_mm"], levels=lev, colors="0.45", linewidths=0.7, linestyles="solid")
    ax.clabel(cs, fmt=fmt, fontsize=7, inline=True, manual=labels_at(cs, ypos=38.4))
    ax.contour(M, U, d["pll_mm"], levels=[thr2], colors="k", linewidths=1.8, linestyles="solid")
    wx, wy = wald_region(t, H, 2, 3, True, False)
    ax.plot(wx, wy, "--", color="C0", lw=1.8, label="95% CR, WT")
    ax.plot([], [], "-k", lw=1.8, label="95%% CR, LRT (%.2f)" % thr2)
    ax.plot(t[2], t[3], "x", color="C3", ms=8, label="MLE")
    ax.set_xlim(0, 7)
    ax.set_xlabel(r"$\sigma_{MN}$ (kPa)")
    ax.set_ylabel(r"$\mu$ (kPa)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("(d)", loc="left")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig3_x_james_bay_pll.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=os.environ.get("JAMES_BAY_DATA"))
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
    with open(os.path.join(OUT, "fig3_x_james_bay_ci.txt"), "w") as f:
        f.write(txt + "\n")
    plot(d)


if __name__ == "__main__":
    main()
