"""Table 2 of Qi & Wang - random field parameters of qc, horizontal CPT at Keswick.

1106 readings (x >= 2000 mm, 5 mm interval), quadratic trend in x (mm).
(a) Moment method (MATLAB Jaksa/MainMoment3.m): residuals from the
    least-squares quadratic trend; sample autocovariance at lags 5:5:1400 mm
    with bandwidth 5 mm;
      "measurement error ignored": ACF fitted to the autocorrelation
      coefficients (Exp/Gau with the point (0, 1); W-M from [nu, s] = [2, 5]);
      "measurement error considered": autocovariance fitted at lags > 0,
      noise variance = sample variance - fitted variance.
(b) MLE, normal random field + measurement noise, quadratic trend
    (MATLAB main1MLENonConsTrendCMN.m, main1MLENonConsTrendCMNWMACF.m).
    The trend coefficients are the GLS estimates for each covariance
    (exact maximisation; see VERIFICATION_ch03.md, V3.3); starting points of
    the covariance parameters as in MATLAB.

The data are not distributed with the book (Jaksa et al. 1994).

Run:  python tab3_2_keswick.py "path\\to\\Horiz2_.txt"   (or set KESWICK_CPT_DATA)
"""
import os
import sys
import json
import numpy as np

from pysitechar.datasets import read_keswick_cpt
from pysitechar.moment import sample_autocovariance, fit_autocovariance, fit_correlation
from pysitechar.noise_mle import fit_noise_mle, scale_of_fluctuation

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def moment(x, qc):
    beta = np.polyfit(x, qc, 2)                       # MATLAB polyfit (descending)
    res = qc - np.polyval(beta, x)
    c0 = np.var(res, ddof=1)
    s0 = np.std(res, ddof=1)
    lags_ = np.r_[0.0, np.arange(5, 1400 + 1e-9, 5)]
    cov, npairs = sample_autocovariance(x, None, res, lags_, 5.0)
    ok = np.r_[True, npairs[1:] > 0]
    lags_, cov = lags_[ok], cov[ok]
    out = {"trend_desc": beta.tolist(), "var": c0, "sd": s0, "lags": lags_.tolist(),
           "autocov": cov.tolist(), "ignored": {}, "considered": {}}
    # measurement error ignored: fit to autocorrelation coefficients
    for acf, st in (("exponential", 25.0), ("gaussian", 50.0), ("matern", [2.0, 5.0])):
        l, nu, sof, rn = fit_correlation(lags_[1:], cov[1:] / c0, acf, start=st)
        out["ignored"][acf] = {"l": l, "nu": nu, "sof": sof, "resnorm": rn, "sd_iv": s0}
    # measurement error considered: fit to autocovariance
    for acf, st in (("exponential", [s0 ** 2, 25.0]), ("gaussian", [s0 ** 2, 50.0])):
        f = fit_autocovariance(lags_, cov, acf, start=st)
        out["considered"][acf] = {"var_iv": f.var_iv, "l": f.l, "sof": f.sof, "var_mn": f.var_mn,
                                  "resnorm": f.resnorm}
    f = fit_autocovariance(lags_, cov, "matern",
                           wm_starts=[[s0 ** 2, 2, 5], [s0 ** 2, 20, 5], [s0 ** 2, 20, 50]])
    out["considered"]["matern"] = {"var_iv": f.var_iv, "l": f.l, "nu": f.nu, "sof": f.sof,
                                   "var_mn": f.var_mn, "resnorm": f.resnorm}
    return out


def mle(x, qc):
    sd = np.std(qc - np.polyval(np.polyfit(x, qc, 2), x), ddof=1)
    c15 = scale_of_fluctuation(1.0, "matern", 1.5)        # SoF / l for nu = 1.5
    starts = {"exponential": [[l0, sd, 0.01] for l0 in (200, 400, 600, 800)],
              "gaussian": [[l0, sd, 0.01] for l0 in (200, 400, 600, 800)],
              "matern": [[50 / c15, 0.25, 0.1, 1.5], [100 / c15, sd, 0.1, 1.5],
                         [180 / c15, sd, 0.1, 1.5]]}
    out = {}
    for acf, st in starts.items():
        r = fit_noise_mle(x, None, qc, acf=acf, trend="1 + x + x^2", starts=st, gls=True,
                          n_restarts=3)
        out[acf] = {"theta": r.theta.tolist(), "l": r.l, "sof": r.sof, "nu": r.nu,
                    "sigma_iv": r.sigma_iv, "sigma_mn": r.sigma_mn, "beta": r.beta.tolist(),
                    "loglik": r.loglik, "bic": r.bic, "n_params": r.theta.size}
        print(r.summary(), flush=True)
    return out


def table(res):
    m = res["moment"]
    L = ["Keswick qc: n = %d; quadratic trend (desc.) %s" % (res["n"], m["trend_desc"]),
         "", "(a) Moment method, sampling interval 5 mm",
         "%-26s %-11s %9s %8s %7s %9s" % ("", "ACF", "SoF (mm)", "sd_iv", "nu", "sd_mn")]
    for acf in ("exponential", "gaussian", "matern"):
        g = m["ignored"][acf]
        L.append("%-26s %-11s %9.0f %8.2f %7s %9s" % ("error ignored", acf, g["sof"], g["sd_iv"],
                                                    "%.1f" % g["nu"] if g["nu"] else "-", "-"))
    for acf in ("exponential", "gaussian", "matern"):
        g = m["considered"][acf]
        mn = "%.3f" % np.sqrt(g["var_mn"]) if g["var_mn"] >= 0 else "Invalid"
        L.append("%-26s %-11s %9.0f %8.2f %7s %9s" % ("error considered", acf, g["sof"],
                                                    np.sqrt(g["var_iv"]),
                                                    "%.1f" % g["nu"] if g.get("nu") else "-", mn))
    L += ["", "(b) MLE",
          "%-11s %9s %6s %8s %8s %8s %11s %11s %10s %9s" % ("ACF", "SoF (mm)", "nu", "sd_iv", "sd_mn",
                                                           "a0", "a1", "a2", "lnL", "BIC")]
    for acf, g in res["mle"].items():
        b = g["beta"]
        L.append("%-11s %9.1f %6s %8.4f %8.4f %8.4f %11.4e %11.4e %10.2f %9.2f"
                 % (acf, g["sof"], "%.4f" % g["nu"] if g["nu"] else "-", g["sigma_iv"],
                    g["sigma_mn"], b[0], b[1], b[2], g["loglik"], g["bic"]))
    return "\n".join(L)


def main(path):
    os.makedirs(OUT, exist_ok=True)
    x, qc = read_keswick_cpt(path)
    res = {"n": len(x), "moment": moment(x, qc)}
    print(table({**res, "mle": {}}), flush=True)
    res["mle"] = mle(x, qc)
    txt = table(res)
    print(txt)
    with open(os.path.join(OUT, "tab3_2_keswick.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, "tab3_2_keswick.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("KESWICK_CPT_DATA")
    if not p:
        sys.exit(__doc__)
    main(p)
