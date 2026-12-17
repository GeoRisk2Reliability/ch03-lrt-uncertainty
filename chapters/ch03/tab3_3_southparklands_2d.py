"""Table 3 (bottom rows) of Qi & Wang - random field parameters from all soundings.

South Parklands CPTs (CC BY 4.0).  One reading per depth window
(lb, lb + 0.005 m], lb = 1.501, 1.501 + dz, ... (MATLAB
VerCPT/multipleBH_WM/Main3EstParaSampleBH.m).  Only windows in which every
selected sounding has a reading are kept, so the data form a complete grid;
the likelihood of the separable 2D W-M field with measurement noise is then
evaluated exactly via the Kronecker structure (seconds instead of hours;
decision of the author, 29 Sep 2026).  Constant mean (GLS).

Cases:  "6570": 50 soundings (0.5 m apart), dz = 0.025 m
        "5555": 50 soundings, dz = 0.03 m
        "660" : 5 soundings 5 m apart (x = 0, 5, 10, 15, 20 m), dz = 0.025 m
(labels = MATLAB point counts; the actual counts are printed).

Run:  python tab3_3_southparklands_2d.py [cpt_folder]
"""
import os
import sys
import json
import numpy as np

from pysitechar.datasets import read_jaksa_cpt
from pysitechar.noise_mle import fit_kronecker_mle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
BOOK = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CPT_DIR = os.path.join(BOOK, "chapters", "chapter 2_limited data", "cpt_data_jaksa")
CASES = {"6570": (0.5, 0.025), "5555": (0.5, 0.03), "660": (5.0, 0.025)}


def grid(cpt, x_step, dz, z_top=5.0, n_soundings=50, tol=0.0101):
    """Complete grid: in each sounding, the reading nearest to each target depth
    1.505, 1.505 + dz, ... (within ``tol``).  The readings are mostly 5 mm apart
    but some steps are 6 mm, so MATLAB's fixed 5 mm windows miss a few depths
    in each sounding; with the nearest reading (<= 10 mm away) every target
    depth is filled in all soundings.  Targets not filled in every sounding
    are dropped."""
    xs_all = np.unique(cpt[:, 0])[:n_soundings]
    xs = xs_all[np.isclose(np.mod(xs_all + 1e-9, x_step), 0, atol=1e-6)]
    targets = np.arange(1.505, z_top + 1e-9, dz)
    cols, ok = [], np.ones(len(targets), bool)
    for x0 in xs:
        s = cpt[cpt[:, 0] == x0]
        j = np.argmin(np.abs(s[:, 1][:, None] - targets[None, :]), axis=0)
        ok &= np.abs(s[j, 1] - targets) <= tol
        cols.append(s[j, 2])
    Y = np.array(cols)[:, ok]                      # (n_x, n_z)
    return xs, targets[ok], Y, len(targets)


def main(folder):
    os.makedirs(OUT, exist_ok=True)
    cpt = read_jaksa_cpt(folder)
    out = {}
    lines = ["Separable W-M, constant mean, measurement noise; complete grids",
             "%-5s %5s %4s %4s | %8s %8s %8s %8s %8s %8s %8s | %10s" % (
                 "case", "n", "n_x", "n_z", "SoF_x", "SoF_z", "nu_x", "nu_z", "sd_iv", "sd_mn", "mu",
                 "lnL")]
    for name, (xstep, dz) in CASES.items():
        xs, zs, Y, n_windows = grid(cpt, xstep, dz)
        sd0 = np.std(Y, ddof=1)
        # MATLAB starts [SoFx, SoFz, nux, nuz, sigma, sigma_mn] = [1, .5, .5, .5, SD, .1], [1, .5, 5, 5, SD, .1]
        # plus MATLAB's own solutions and a spread of (SoF_x, nu_x): nu_x is
        # poorly identified with soundings 0.5 m apart and the likelihood is
        # multimodal; the largest maximum is kept
        starts = [[1.0, 0.5, sd0, 0.1, 0.5, 0.5], [1.0, 0.5, sd0, 0.1, 5.0, 5.0],
                  [0.415, 0.420, 0.351, 0.0099, 0.0209, 1.13], [0.458, 0.410, 0.350, 0.0143, 0.0265, 1.15],
                  [1.74, 0.376, 0.399, 0.036, 0.102, 1.22]]
        starts += [[ax, 0.45, sd0, 0.02, nx, 1.2] for ax in (0.3, 1.0, 3.0) for nx in (0.1, 1.0, 5.0)]
        r = fit_kronecker_mle(xs, zs, Y, starts, n_restarts=3)
        t = r["theta"]
        out[name] = {"n": r["n"], "n_x": len(xs), "n_z": len(zs), "windows": n_windows,
                     "z_range": [float(zs.min()), float(zs.max())], "theta": t.tolist(),
                     "sof_x": t[0], "sof_z": t[1], "sigma_iv": t[2], "sigma_mn": t[3],
                     "nu_x": t[4], "nu_z": t[5], "mu": r["mu"], "loglik": r["loglik"],
                     "bic": r["bic"]}
        lines.append("%-5s %5d %4d %4d | %8.3f %8.3f %8.3f %8.3f %8.3f %8.4f %8.3f | %10.2f"
                     % (name, r["n"], len(xs), len(zs), t[0], t[1], t[4], t[5], t[2], t[3], r["mu"],
                        r["loglik"]))
        print(lines[-1], "  depths %.3f-%.3f m, %d of %d windows complete"
              % (zs.min(), zs.max(), len(zs), n_windows), flush=True)
    txt = "\n".join(lines)
    with open(os.path.join(OUT, "tab3_3_southparklands_2d.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(OUT, "tab3_3_southparklands_2d.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else CPT_DIR)
