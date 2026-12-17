"""Figure A1 of Qi & Wang - a realisation with an invalid WT CI of SoF_x.

Same data as the manuscript figure (SoFx_loglike_dx12_dz1_100points_6real.fig):
Table A1 layout (b) dx = 12 m (x = 4:12:40 m, z = 1:1:20 m; 80 points - the
"100points" in the MATLAB file name is a mislabel), realisation 6, the first
realisation whose WT CI of lx is invalid.  Max ln L 23.71 and threshold 21.79
as in MATLAB; the MLE lies in the flat part of the profile (Python SoF_x
0.70 m, MATLAB 0.38 m; see V3.9).  Profile
log-likelihood of SoF_x = 2 lx (lx fixed, the other parameters maximised),
95% LRT threshold, the true value (16 m) and the WT (lognormal)
approximation where it exists.

Run:  python figA1_invalid_wt.py   (needs output/rf500_appendix.npz, from tabA1_coverage.py)
"""
import os
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")


def main():
    from pysitechar.mle import fit_mle, neg_log_likelihood, trend_matrix
    from pysitechar.random_field import lags
    from pysitechar.noise_mle import _minimise_with_fixed, lrt_threshold
    d = np.load(os.path.join(OUT, "rf500_appendix.npz"))
    coor, rf = d["coor"], d["rf"]
    cov = json.load(open(os.path.join(OUT, "tabA1_coverage.json")))["b_dx12"]
    xs, zs = np.arange(4, 40.001, 12), np.arange(1, 21.0)
    f = np.isin(coor[:, 0], xs) & np.isin(coor[:, 1], zs)
    x, z = coor[f, 0], coor[f, 1]
    dx, dz = lags(x, z)
    X = trend_matrix(x, z, "1")
    i = next(k for k in range(500) if cov["invalid"][k] and cov["lrt"][k])
    y = rf[i, f]
    r = fit_mle(x, z, y)

    def nll(t):
        return neg_log_likelihood(t, y, dx, dz, X)
    grid_lx = np.unique(np.r_[np.geomspace(0.05, 40, 80), r.theta[0]])
    pll = []
    for v in grid_lx:
        best = min((_minimise_with_fixed(nll, s, {0: v}, 2) for s in
                    ([v, *r.theta[1:]], [v, 2.0, 15.0, 70.0])), key=lambda o: o[1])
        pll.append(-best[1])
    pll = np.array(pll)
    mll = max(-r.nll, pll.max())
    thr = lrt_threshold(mll)
    sd = r.std_log[0]
    print("realisation %d: lx %.3f (SoF_x %.3f m), SD ln lx %s, ln L %.2f; lnL at true lx profile %.2f, "
          "threshold %.2f" % (i + 1, r.theta[0], 2 * r.theta[0], sd, -r.nll,
                              np.interp(8.0, grid_lx, pll), thr))
    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    use_book_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot(2 * grid_lx, pll, "-k", lw=2, label="Profile log-likelihood (LRT)")
    if np.isfinite(sd) and sd < 1e3:
        ax.plot(2 * grid_lx, mll - (np.log(grid_lx) - np.log(r.theta[0])) ** 2 / 2 / sd ** 2, "-.",
                color="C3", label="Lognormal approximation (WT), SD ln = %.1f" % sd)
    ax.axhline(thr, ls="--", color="C0", label="95% threshold")
    ax.axvline(16, ls=":", color="0.3", label="True SoF$_x$ = 16 m")
    ax.plot(2 * r.theta[0], -r.nll, "xr", ms=8, label="MLE")
    ax.set_xscale("log")
    ax.set_ylim(mll - 6, mll + 0.5)
    ax.set_xlabel("SoF$_x$ (m)")
    ax.set_ylabel("Log-likelihood")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "figA1_invalid_wt.png"))


if __name__ == "__main__":
    main()
