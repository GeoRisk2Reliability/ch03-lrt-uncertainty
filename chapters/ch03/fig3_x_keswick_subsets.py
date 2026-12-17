"""Figure 10 of Qi & Wang - SoF from subsets of the Keswick CPT data.

(a, b) Effect of the sampling interval (domain fixed, 5525 mm): every s-th
       reading, s = 1, 2, 4, 8, 16 (5-80 mm), always including the last
       (1106th) reading (MATLAB flag = [1 3 5 9 17]).
       Moment method: lags s*5 : s*5 : 1400 mm, bandwidth s*5 mm
       (MainMoment3.m); MLE (main1MLENonConsTrend*.m).
(c, d) Effect of the domain size (interval 5 mm): the first N readings,
       N = 100, 200, ..., 1000, 1106 (domain = 5N - 5 mm).  Moment method:
       lags 5 : 5 : 5N/4 mm, bandwidth 5 mm.
Three ACFs: single exponential, Gaussian, Whittle-Matern (measurement noise
and quadratic trend throughout; moment method = "error considered").

Run:  python fig3_x_keswick_subsets.py "path\\to\\Horiz2_.txt" [--jobs N] [--recompute]
      (or set KESWICK_CPT_DATA)
"""
import os
import sys
import json
import argparse
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
CACHE = os.path.join(OUT, "fig3_x_keswick_subsets.json")
SPACINGS = [1, 2, 4, 8, 16]
NDP = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1106]
ACFS = ("exponential", "gaussian", "matern")
# Moment method at 80 mm: only one lag (80 mm) lies within the correlated range,
# and the lag-0 value contains the unknown noise variance, so variance and SoF
# trade off without limit (fitted variance >> sample variance, noise variance
# < 0).  Marked "not identifiable" (VERIFICATION_ch03.md, V3.6).
NOT_IDENTIFIABLE = {("moment", "spacing", 16)}


def subset(x, qc, kind, v):
    if kind == "spacing":
        k = (len(x) - 1) % v                    # include the last reading
        return x[k::v], qc[k::v]
    return x[:v], qc[:v]


def moment_case(args):
    from pysitechar.moment import sample_autocovariance, fit_autocovariance
    x, qc, kind, v = args
    xs, qs = subset(x, qc, kind, v)
    res = qs - np.polyval(np.polyfit(xs, qs, 2), xs)
    s0 = np.std(res, ddof=1)
    if kind == "spacing":
        step, top = 5.0 * v, 1400.0
    else:
        step, top = 5.0, 5.0 * v / 4
    lags_ = np.r_[0.0, np.arange(step, top + 1e-9, step)]
    cov, npairs = sample_autocovariance(xs, None, res, lags_, step)
    ok = np.r_[True, npairs[1:] > 0]
    lags_, cov = lags_[ok], cov[ok]
    out = {}
    for acf, st in (("exponential", [s0 ** 2, 25.0]), ("gaussian", [s0 ** 2, 50.0])):
        f = fit_autocovariance(lags_, cov, acf, start=st)
        out[acf] = {"sof": f.sof, "var_mn": f.var_mn}
    f = fit_autocovariance(lags_, cov, "matern",
                           wm_starts=[[s0 ** 2, 2, 5], [s0 ** 2, 20, 5], [s0 ** 2, 20, 50]])
    out["matern"] = {"sof": f.sof, "nu": f.nu, "var_mn": f.var_mn}
    return ("moment", kind, v), out


def mle_case(args):
    from pysitechar.noise_mle import fit_noise_mle
    x, qc, kind, v, acf = args
    xs, qs = subset(x, qc, kind, v)
    sd = np.std(qs - np.polyval(np.polyfit(xs, qs, 2), xs), ddof=1)
    if acf == "matern":
        starts = [[50, 0.25, 0.1, 1.5], [100, sd, 0.1, 1.5], [180, sd, 0.1, 1.5]]   # SoF form
    else:
        starts = [[l0, sd, 0.01] for l0 in (200, 400, 600, 800)]
    r = fit_noise_mle(xs, None, qs, acf=acf, trend="1 + x + x^2", starts=starts, gls=True,
                      sof_param=(acf == "matern"))
    return ("mle", kind, v, acf), {"sof": r.sof, "nu": r.nu, "sigma_iv": r.sigma_iv,
                                   "sigma_mn": r.sigma_mn, "loglik": r.loglik, "n": len(xs)}


def _run(task):
    return moment_case(task[1:]) if task[0] == "moment" else mle_case(task[1:])


def compute(path, jobs):
    from pysitechar.datasets import read_keswick_cpt
    x, qc = read_keswick_cpt(path)
    cases = [("spacing", s) for s in SPACINGS] + [("ndp", n) for n in NDP]
    tasks = [("moment", x, qc, k, v) for k, v in cases]
    tasks += [("mle", x, qc, k, v, a) for k, v in cases for a in ACFS]
    tasks.sort(key=lambda t: -(t[4] if t[3] == "ndp" else 1106 // t[4]) * (t[0] == "mle"))
    from multiprocessing import Pool
    with Pool(jobs) as pool:
        res = pool.map(_run, tasks, chunksize=1)
    out = {"moment": {}, "mle": {}}
    for key, val in res:
        if key[0] == "moment":
            out["moment"]["%s_%d" % key[1:]] = val
        else:
            out["mle"].setdefault("%s_%d" % key[1:3], {})[key[3]] = val
    with open(CACHE, "w") as f:
        json.dump(out, f, indent=1, default=float)
    return out


def summarise(d):
    L = ["SoF (mm) from subsets of the Keswick CPT", "",
         "%-12s | %-26s | %-26s" % ("case", "moment: Exp  Gau  W-M (nu)", "MLE: Exp  Gau  W-M (nu)")]
    for kind, vals in (("spacing", SPACINGS), ("ndp", NDP)):
        for v in vals:
            key = "%s_%d" % (kind, v)
            m, e = d["moment"][key], d["mle"][key]
            lab = ("interval %d mm" % (5 * v)) if kind == "spacing" else ("N = %d" % v)
            L.append("%-12s | %6.0f %6.0f %6.0f (%5.1f) | %6.0f %6.0f %6.0f (%5.2f)"
                     % (lab, m["exponential"]["sof"], m["gaussian"]["sof"], m["matern"]["sof"],
                        m["matern"]["nu"], e["exponential"]["sof"], e["gaussian"]["sof"],
                        e["matern"]["sof"], e["matern"]["nu"]))
    return "\n".join(L)


def plot(d):
    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    use_book_style()
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    mk = {"exponential": ("o", "C0", "Single exponential"), "gaussian": ("^", "C3", "Gaussian"),
          "matern": ("D", "C2", "Whittle-Matérn")}
    panels = [(axs[0, 0], "moment", "spacing", "(a) moment method"),
              (axs[0, 1], "mle", "spacing", "(b) MLE"),
              (axs[1, 0], "moment", "ndp", "(c) moment method"),
              (axs[1, 1], "mle", "ndp", "(d) MLE")]
    for ax, meth, kind, title in panels:
        vals = SPACINGS if kind == "spacing" else NDP
        keep = [v for v in vals if (meth, kind, v) not in NOT_IDENTIFIABLE]
        xv = [5 * v for v in keep] if kind == "spacing" else [5 * v - 5 for v in keep]
        for acf, (m, c, lab) in mk.items():
            ax.plot(xv, [d[meth]["%s_%d" % (kind, v)][acf]["sof"] for v in keep], m + "-",
                    color=c, mfc="none", ms=6, lw=0.8, label=lab)
        for (mm, kk, v) in NOT_IDENTIFIABLE:
            if (mm, kk) == (meth, kind):
                xp = 5 * v if kind == "spacing" else 5 * v - 5
                ax.axvline(xp, color="0.6", ls=":", lw=1)
                ax.text(xp - 1, 0.5, "not\nidentifiable", transform=ax.get_xaxis_transform(),
                        ha="right", va="center", fontsize=8, color="0.35")
        ax.set_xlabel("Sampling interval (mm)" if kind == "spacing" else "Domain size (mm)")
        ax.set_ylabel("Estimated SoF (mm)")
        ax.set_title(title, loc="left", fontsize=10)
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig3_x_keswick_subsets.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=os.environ.get("KESWICK_CPT_DATA"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(CACHE) and not a.recompute:
        d = json.load(open(CACHE))
    else:
        if not a.data:
            sys.exit(__doc__)
        d = compute(a.data, a.jobs)
    txt = summarise(d)
    print(txt)
    with open(os.path.join(OUT, "fig3_x_keswick_subsets.txt"), "w") as f:
        f.write(txt + "\n")
    plot(d)


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    main()
