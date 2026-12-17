"""Table 1 of Qi & Wang - random field parameters of the James Bay su data.

(a) Moment method: sample autocovariance with lag step dl and bandwidth w,
    single exponential and Gaussian autocovariance fitted by least squares
    (MATLAB momentMethod2.m).
(b) MLE, normal random field with measurement noise, isotropic ACF, constant
    or linear trend (MATLAB main3MLEmethodConsTrend2.m, main3MLEmethod.m),
    plus the fit with the mean fixed at the sample mean, as done by DeGroot and
    Baecher (1993) (main3MLEmethodConsFixedTrend.m).

The James Bay data are not distributed with the book (DeGroot and Baecher
1993; request them from the authors).  Give the path of the data file:

Run:  python tab3_1_james_bay.py "path\\to\\James Bay Field Vane data.xlsx"
      (or set the environment variable JAMES_BAY_DATA)
"""
import os
import sys
import json
import numpy as np

from pysitechar.datasets import read_james_bay
from pysitechar.moment import moment_method
from pysitechar.noise_mle import fit_noise_mle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

# (lag step dl, bandwidth w, number of lags): lags 0:dl:240 m
MOMENT_CASES = [(15, 30), (15, 15), (10, 20), (10, 10)]


def main(path):
    os.makedirs(OUT, exist_ok=True)
    x, y, su = read_james_bay(path)
    res = {"n": len(su), "mean": su.mean(), "var": su.var(ddof=1), "moment": {}, "mle": {}}
    lines = ["James Bay su: n = %d, mean = %.4f kPa, variance = %.4f kPa^2"
             % (len(su), su.mean(), su.var(ddof=1)), "",
             "(a) Moment method (constant mean)",
             "%-10s %-9s | %8s %8s %9s | %8s %8s %8s" % ("lag step", "bandwidth", "SoF_exp",
                                                         "var_iv", "var_mn", "SoF_gau",
                                                         "var_iv", "var_mn")]
    for dl, w in MOMENT_CASES:
        lags_, cov, npairs, fits = moment_method(x, y, su, dl, 240 // dl + 1, w,
                                                 acfs=("exponential", "gaussian", "matern"))
        e, g, m = fits["exponential"], fits["gaussian"], fits["matern"]
        res["moment"]["%d_%d" % (dl, w)] = {
            "lags": lags_.tolist(), "autocov": cov.tolist(), "npairs": npairs.tolist(),
            **{a: {"var_iv": f.var_iv, "l": f.l, "sof": f.sof, "var_mn": f.var_mn,
                   "nu": f.nu, "resnorm": f.resnorm} for a, f in fits.items()}}
        lines.append("%-10d %-9d | %8.1f %8.1f %9s | %8.1f %8.1f %8.1f"
                     % (dl, w, e.sof, e.var_iv, "%.1f" % e.var_mn if e.valid else "Invalid",
                        g.sof, g.var_iv, g.var_mn))
    lines += ["", "(b) Maximum likelihood (normal field + measurement noise, isotropic)",
              "%-22s | %7s %7s %7s %8s %11s %11s %9s" % ("case", "SoF", "var_iv", "var_mn",
                                                          "beta1", "beta_x", "beta_y", "lnL")]
    cases = [("exp, constant", "exponential", "1", None),
             ("exp, linear", "exponential", "1 + x + z", None),
             ("gau, constant", "gaussian", "1", None),
             ("gau, linear", "gaussian", "1 + x + z", None),
             ("exp, mean fixed", "exponential", "1", {3: 37.665})]
    for name, acf, trend, fixed in cases:
        f = fit_noise_mle(x, y, su, acf=acf, trend=trend, fixed=fixed)
        b = list(f.beta) + [np.nan] * (3 - len(f.beta))
        res["mle"][name] = {"theta": f.theta.tolist(), "l": f.l, "sof": f.sof,
                            "var_iv": f.sigma_iv ** 2, "var_mn": f.sigma_mn ** 2,
                            "beta": f.beta.tolist(), "loglik": f.loglik}
        lines.append("%-22s | %7.1f %7.1f %7.1f %8.2f %11.3e %11.3e %9.2f"
                     % (name, f.sof, f.sigma_iv ** 2, f.sigma_mn ** 2, b[0], b[1], b[2], f.loglik))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "tab3_1_james_bay.txt"), "w") as fh:
        fh.write(txt + "\n")
    with open(os.path.join(OUT, "tab3_1_james_bay.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    return res


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("JAMES_BAY_DATA")
    if not p:
        sys.exit(__doc__)
    main(p)
