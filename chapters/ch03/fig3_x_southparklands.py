"""Figure 9 and Table 3 (single soundings) of Qi & Wang - South Parklands CPTs.

50 vertical CPT soundings, 0.5 m apart (Jaksa 1995, 2007; CC BY 4.0, the
files Cd1.txt ... Cd51.txt used in Chapter 2).  For each sounding, the qc
readings deeper than 1.5 m (5 mm interval, ~700 readings) are fitted with a
1D normal random field: W-M ACF, constant mean, measurement noise
(MATLAB Jaksa/VerCPT/1d/main1MLENonConsTrendCMNWMACF.m).  For each sounding:
MLE, WT 95% CI (est*exp(+-2 SD)) and LRT 95% CI of SoF_z.
Table 3: statistics of the 50 sets of estimates.
Figure 9: (a) qc profiles, (b) SoF_z and its LRT 95% CI for each sounding,
compared with the SoF_z estimated from all 50 soundings (tab3_3_southparklands_2d.py).

Run:  python fig3_x_southparklands.py [cpt_folder] [--jobs N] [--recompute]
"""
import os
import sys
import json
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
CACHE = os.path.join(OUT, "fig3_x_southparklands.json")
BOOK = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CPT_DIR = os.path.join(BOOK, "chapters", "chapter 2_limited data", "cpt_data_jaksa")
N_SOUNDINGS = 50
Z_MIN = 1.5
SOF_ALL_DEFAULT = 0.42        # MATLAB, 6570 points from 50 soundings (replaced by the 2D result)


def fit_one(args):
    from pysitechar.noise_mle import fit_noise_mle, wald_ci, lrt_bounds
    i, z, qc = args
    sd = np.std(qc, ddof=1)
    starts = [[1.0, sd, 0.1 * sd, 1.5], [1.0, sd, 0.1 * sd, 20.0]]      # MATLAB [SoF, sigma, sigma_mn, nu]
    r = fit_noise_mle(z, None, qc, acf="matern", trend="1", starts=starts, gls=True,
                      sof_param=True, n_restarts=2)
    _, s = wald_ci(r, q=2.0, d=0.001, gls=True)
    lo, hi = lrt_bounds(r, 0, gls=True)
    return {"sounding": i + 1, "n": len(z), "sof": r.sof, "nu": r.nu, "sigma_iv": r.sigma_iv,
            "sigma_mn": r.sigma_mn, "mu": r.beta[0], "loglik": r.loglik,
            "sd_log_sof": s[0], "wt": [r.sof * np.exp(-2 * s[0]), r.sof * np.exp(2 * s[0])],
            "lrt": [lo, hi]}


def load(folder):
    from pysitechar.datasets import read_jaksa_cpt
    cpt = read_jaksa_cpt(folder)
    xs = np.unique(cpt[:, 0])[:N_SOUNDINGS]
    out = []
    for i, x0 in enumerate(xs):
        s = cpt[(cpt[:, 0] == x0) & (cpt[:, 1] > Z_MIN)]
        out.append((i, s[:, 1], s[:, 2]))
    return cpt, out


def compute(folder, jobs):
    _, data = load(folder)
    from multiprocessing import Pool
    with Pool(jobs) as pool:
        res = pool.map(fit_one, data, chunksize=1)
    with open(CACHE, "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


def sof_all():
    p = os.path.join(OUT, "tab3_3b_southparklands_matlabset.json")      # MATLAB's point rule
    if os.path.exists(p):
        d = json.load(open(p))
        if "6570" in d:
            return d["6570"]["sof_z"]
    p = os.path.join(OUT, "tab3_3_southparklands_2d.json")
    if os.path.exists(p):
        d = json.load(open(p))
        if "6570" in d:
            return d["6570"]["theta"][1]
    return SOF_ALL_DEFAULT


def summarise(res):
    ref = sof_all()
    keys = ("sof", "nu", "sigma_iv", "sigma_mn", "mu")
    E = np.array([[r[k] for k in keys] for r in res])
    L = ["Table 3 (single soundings, depth > %.1f m, W-M, constant mean)" % Z_MIN,
         "%-22s %9s %9s %9s %9s %9s" % ("", "SoF_z (m)", "nu_z", "sigma_iv", "sigma_mn", "mu"),
         "%-22s " % "mean" + " ".join("%9.3f" % v for v in E.mean(0)),
         "%-22s " % "SD" + " ".join("%9.4f" % v for v in E.std(0, ddof=1)),
         "%-22s " % "COV" + " ".join("%9.2f" % v for v in E.std(0, ddof=1) / E.mean(0)),
         "%-22s " % "max" + " ".join("%9.3f" % v for v in E.max(0)),
         "%-22s " % "min" + " ".join("%9.3f" % v for v in E.min(0)), ""]
    for name, key in (("LRT", "lrt"), ("WT", "wt")):
        cover, dist = 0, []
        for r in res:
            lo, hi = r[key]
            lo = 0.0 if lo is None else lo
            hi = np.inf if hi is None else hi
            if lo <= ref <= hi:
                cover += 1
            else:
                dist.append((r["sounding"], min(abs(lo - ref), abs(hi - ref))))
        L.append("%s 95%% CIs covering SoF_z = %.3f m (all soundings): %d of %d" % (name, ref, cover,
                                                                                  len(res)))
        if dist:
            L.append("   not covering (sounding: distance, m): " +
                     ", ".join("%d: %.3f" % d for d in dist))
    rmse = np.sqrt(np.mean((E[:, 0] - ref) ** 2))
    L.append("RMSE of single-sounding SoF_z about %.3f m: %.3f m" % (ref, rmse))
    return "\n".join(L)


def plot(res, folder):
    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    use_book_style()
    cpt, _ = load(folder)
    ref = sof_all()
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axs[0]
    for x0 in np.unique(cpt[:, 0])[:N_SOUNDINGS]:
        s = cpt[cpt[:, 0] == x0]
        ax.plot(s[:, 2], s[:, 1], "-", color="0.3", lw=0.3, alpha=0.6)
    ax.axhline(Z_MIN, color="C3", ls="--", lw=1)
    ax.text(ax.get_xlim()[1] if False else 0.98, Z_MIN, "1.5 m", color="C3", ha="right", va="bottom",
            transform=ax.get_yaxis_transform(), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(r"$q_c$ (MPa)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("(a) cone tip resistance, 50 soundings", loc="left", fontsize=10)
    ax = axs[1]
    for r in res:
        lo, hi = r["lrt"]
        ok = lo is not None and hi is not None and lo <= ref <= hi
        ax.plot([r["sounding"]] * 2, [lo or 0, hi or 2], "-", color="C0" if ok else "C3", lw=1.2)
        ax.plot(r["sounding"], r["sof"], "o", color="C0" if ok else "C3", mfc="none", ms=4)
    ax.axhline(ref, ls="--", color="k", lw=1)
    ax.plot([], [], "o-", color="C0", mfc="none", label="single sounding: MLE and 95% LRT CI")
    ax.plot([], [], "o-", color="C3", mfc="none", label="CI not covering the 50-sounding value")
    ax.plot([], [], "--k", label="SoF$_z$ from 50 soundings (%.2f m)" % ref)
    ax.set_xlim(0, 51)
    ax.set_xlabel("Sounding number")
    ax.set_ylabel("SoF$_z$ (m)")
    ax.legend(fontsize=8)
    ax.set_title("(b) SoF$_z$ from single soundings", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig3_x_southparklands.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=CPT_DIR)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--recompute", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(CACHE) and not a.recompute:
        res = json.load(open(CACHE))
    else:
        res = compute(a.folder, a.jobs)
    txt = summarise(res)
    print(txt)
    with open(os.path.join(OUT, "fig3_x_southparklands.txt"), "w") as f:
        f.write(txt + "\n")
    plot(res, a.folder)


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    main()
