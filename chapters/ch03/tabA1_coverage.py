"""Table A1 of Qi & Wang - coverage of 95% confidence regions, WT vs LRT.

500 realisations of a 2D lognormal random field (ellipsoidal exponential ACF,
lx = 8 m, lz = 2 m (SoF 16 m, 4 m), sigma = 15, mu = 70, no measurement
noise) stored by the original MATLAB code (SimData6_Manu/RF500real.xlsx,
grid x = 4:4:160 m, z = 1:1:40 m; unseeded, so the stored realisations are
reused).  For each data layout and realisation: MLE (Chapter 2 model,
pysitechar.mle.fit_mle = MATLAB ParaEst0711.m), then
  WT : (A - B)' H (A - B) <= chi2(0.95, k), A = [ln lx, ln lz, ln sigma, mu]
       true, B = estimate, H = Hessian of -ln L w.r.t. A (step 0.01);
  LRT: 2 (ln L_max - ln L_true) < chi2(0.95, k);
  invalid WT CI: SD of ln lx or ln lz is not real (negative variance) or > 10
  (MATLAB plotCILogNormlized.m: SD == 0 | SD > 10).
k = 4 (2D) or 3 (1D: lz, sigma, mu; one borehole, 40 depths).

Layouts (identified by matching MATLAB's stored estimates):
  (a) 1D: x = 4, z = 1:1:40                                      (n = 40)
  (b) dx series: x = 4:dx:40, z = 1:1:20, dx = 4, 8, 12, 16, 20  (n = 200, 100, 80, 60, 40)
      dz series: x = 4:4:40, z = 1:dz:20, dz = 2, 3, 4, 5        (n = 100, 70, 50, 40)
  (c) x = 4, 12, ... (4-10 boreholes, 8 m apart), z = 1:2:19     (n = 40-100)

Run:  python tabA1_coverage.py [--jobs N]
"""
import os
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
RF = os.path.join(OUT, "rf500_appendix.npz")
MATLAB_XLSX = r"D:\matlab code\GeoM2S\CollectedData\SimData6_Manu\RF500real.xlsx"
TRUE = np.array([8.0, 2.0, 15.0, 70.0])


def layouts():
    L = {"a_1D": (np.array([4.0]), np.arange(1, 41.0))}
    for dx in (4, 8, 12, 16, 20):
        L["b_dx%d" % dx] = (np.arange(4, 40.001, dx), np.arange(1, 21.0))
    for dz in (2, 3, 4, 5):
        L["b_dz%d" % dz] = (np.arange(4, 40.001, 4), np.arange(1, 20.001, dz))
    for nb in (10, 8, 6, 4):
        L["c_n%d" % (10 * nb)] = (4 + 8.0 * np.arange(nb), np.arange(1, 20.0, 2))
    return L


def load_rf():
    if not os.path.exists(RF):
        import pandas as pd
        c = pd.read_excel(MATLAB_XLSX, sheet_name=None, header=None)
        np.savez_compressed(RF, coor=c["Sheet1"].values.astype(float),
                            rf=c["Sheet2"].values.astype(float))
    d = np.load(RF)
    return d["coor"], d["rf"]


def one(args):
    from scipy.stats import chi2
    from pysitechar.mle import fit_mle, neg_log_likelihood, trend_matrix, hessian_log
    from pysitechar.optimize import fminsearch
    from pysitechar.random_field import lags
    name, x, z, y = args
    if name == "a_1D":
        # lx is irrelevant (one borehole): fixed at 1 as in MATLAB; theta = [lz, sigma, mu]
        dx, dz = lags(x, z)
        X = trend_matrix(x, z, "1")

        def f3(t):
            return neg_log_likelihood([1.0, t[0], t[1], t[2]], y, dx, dz, X)
        sd, m = np.std(y, ddof=1), np.mean(y)
        best, fb = None, np.inf
        for lz0 in (1.0, 10.0, 30.0):
            t = np.array([lz0, sd, m])
            for _ in range(3):
                t, fv = fminsearch(f3, t)
            if fv < fb:
                best, fb = t, fv
        H = hessian_log(f3, best, 0.01, n_log=2)
        est, tru, k = best, TRUE[1:], 3
        nll_true = f3(tru)
        n_log = 2
    else:
        r = fit_mle(x, z, y)
        H, est, fb, tru, k, n_log = r.hessian, r.theta, r.nll, TRUE, 4, 3
        dx, dz = lags(x, z)
        nll_true = neg_log_likelihood(tru, y, dx, dz, trend_matrix(x, z, "1"))
    A = np.r_[np.log(tru[:n_log]), tru[n_log:]]
    B = np.r_[np.log(est[:n_log]), est[n_log:]]
    q = chi2.ppf(0.95, k)
    wt = float((A - B) @ H @ (A - B)) <= q
    lrt = 2 * (nll_true - fb) < q
    with np.errstate(invalid="ignore"):
        try:
            var = np.diag(np.linalg.inv(H))
        except np.linalg.LinAlgError:
            var = np.full(k, np.nan)
    ncheck = 1 if name == "a_1D" else 2                # lz only (1D); lx and lz (2D)
    v = var[:ncheck]
    invalid = bool(np.any(~(v > 0)) or np.any(np.sqrt(np.abs(v)) > 10))
    return name, est.tolist(), bool(wt), bool(lrt), invalid, float(-fb)


def main(jobs):
    os.makedirs(OUT, exist_ok=True)
    coor, rf = load_rf()
    tasks = []
    for name, (xs, zs) in layouts().items():
        f = np.isin(coor[:, 0], xs) & np.isin(coor[:, 1], zs)
        for i in range(rf.shape[0]):
            tasks.append((name, coor[f, 0], coor[f, 1], rf[i, f]))
    from multiprocessing import Pool
    with Pool(jobs) as pool:
        res = pool.map(one, tasks, chunksize=20)
    out = {}
    for name, est, wt, lrt, inv, ll in res:
        o = out.setdefault(name, {"est": [], "wt": [], "lrt": [], "invalid": [], "loglik": []})
        o["est"].append(est)
        o["wt"].append(wt)
        o["lrt"].append(lrt)
        o["invalid"].append(inv)
        o["loglik"].append(ll)
    with open(os.path.join(OUT, "tabA1_coverage.json"), "w") as f:
        json.dump(out, f)
    lines = ["%-8s %4s %8s %8s %10s" % ("layout", "n", "CP(WT)", "CP(LRT)", "invalid WT")]
    for name, (xs, zs) in layouts().items():
        o = out[name]
        n = int(np.isin(coor[:, 0], xs).sum() / 40 * len(zs)) if name != "a_1D" else 40
        lines.append("%-8s %4d %7.1f%% %7.1f%% %9.1f%%" % (name, len(xs) * len(zs), 100 * np.mean(o["wt"]),
                                                          100 * np.mean(o["lrt"]), 100 * np.mean(o["invalid"])))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(OUT, "tabA1_coverage.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    main(ap.parse_args().jobs)
