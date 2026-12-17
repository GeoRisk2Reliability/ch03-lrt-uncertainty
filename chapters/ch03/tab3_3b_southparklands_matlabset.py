"""Table 3 (bottom rows) on MATLAB's own point sets - full covariance matrix.

MATLAB's window rule (Main3EstParaSampleBH.m): one reading in each window
(lb, lb + 0.005 m], lb = 1.501, 1.501 + dz, ..., 5 m, all 50 soundings (or
x = 0, 5, 10, 15, 20 m).  This gives 669 / 5520 / 6636 points; MATLAB's runs
had 660 / 5555 / 6570 - the ~1% difference comes from readings lying exactly
on window edges, decided by floating-point rounding in MATLAB (the exact
MATLAB sets cannot be recovered).  Separable W-M, constant mean,
measurement noise; full covariance (no grid needed), fminsearch from
MATLAB's start points, MATLAB's solutions and the complete-grid solutions.

Run:  python tab3_3b_southparklands_matlabset.py [cpt_folder]   (~1-3 h)
"""
import os
import sys
import json
import time
import numpy as np

from pysitechar.datasets import read_jaksa_cpt
from pysitechar.noise_mle import fit_separable_mle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
BOOK = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CPT_DIR = os.path.join(BOOK, "chapters", "chapter 2_limited data", "cpt_data_jaksa")
# case: (sounding x values, dz, z0, MATLAB solution [SoFx, SoFz, sd, sd_mn, nux, nuz])
MATLAB = {"6570": [0.41529, 0.420484, 0.351121, 0.0099, 0.0208711, 1.13151],
          "5555": [0.457571, 0.410363, 0.349737, 0.0143444, 0.0265369, 1.14792],
          "660": [1.74275, 0.37606, 0.399168, 0.0357, 0.102341, 1.22075]}


def select(cpt, xs, dz, z0, top=5.0):
    """One reading per window (lb, lb + 0.005], lb = z0 + k dz <= top.
    Depths are rounded to 0.1 mm first: the readings are at arbitrary mm
    depths (79% not at a multiple of 5 mm), so some lie exactly on a window
    edge, where floating-point noise would otherwise decide."""
    z = np.round(cpt[:, 1], 4)
    lb = np.round(z0 + dz * np.arange(int((top - z0) / dz + 1e-9) + 1), 4)
    f = np.zeros(len(cpt), bool)
    for b in lb:
        f |= (z > b) & (z <= np.round(b + 0.005, 4))
    return cpt[f & np.isin(cpt[:, 0], xs)]


def main(folder):
    os.makedirs(OUT, exist_ok=True)
    cpt = read_jaksa_cpt(folder)
    x50 = np.unique(cpt[:, 0])[:50]
    cases = {"660": (np.array([0, 5, 10, 15, 20.0]), 0.025, 1.501),
             "5555": (x50, 0.03, 1.501),
             "6570": (x50, 0.025, 1.501)}
    grid = {}
    p = os.path.join(OUT, "tab3_3_southparklands_2d.json")
    if os.path.exists(p):
        grid = json.load(open(p))
    path = os.path.join(OUT, "tab3_3b_southparklands_matlabset.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for name, (xs, dz, z0) in cases.items():
        if name in out:
            continue
        d = select(cpt, xs, dz, z0)
        sd0 = np.std(d[:, 2], ddof=1)
        starts = [MATLAB[name]]
        if name in grid:
            g = grid[name]
            starts.append([g["sof_x"], g["sof_z"], g["sigma_iv"], max(g["sigma_mn"], 0.01),
                           g["nu_x"], g["nu_z"]])
        starts.append([1.0, 0.5, sd0, 0.1, 0.5, 0.5])
        t0 = time.time()
        print("%s: %d points (z0 = %.3f m, dz = %.3f m)" % (name, len(d), z0, dz), flush=True)
        r = fit_separable_mle(d[:, 0], d[:, 1], d[:, 2], starts, n_restarts=2, verbose=True)
        from pysitechar.noise_mle import SeparableNoiseNLL
        ll_mat = -SeparableNoiseNLL(d[:, 0], d[:, 1], d[:, 2]).concentrated(MATLAB[name])
        t = r["theta"]
        out[name] = {"n": r["n"], "z0": z0, "dz": dz, "theta": t.tolist(), "sof_x": t[0],
                     "sof_z": t[1], "sigma_iv": t[2], "sigma_mn": t[3], "nu_x": t[4], "nu_z": t[5],
                     "mu": float(r["beta"][0]), "loglik": r["loglik"],
                     "loglik_at_matlab_estimate": ll_mat, "minutes": (time.time() - t0) / 60}
        print("  -> %s, lnL %.2f (at MATLAB estimate %.2f), %.0f min"
              % (np.round(t, 4), r["loglik"], ll_mat, (time.time() - t0) / 60), flush=True)
        with open(path, "w") as f:
            json.dump(out, f, indent=1, default=float)


def keep_awake():
    """Windows: prevent idle sleep while this process runs (released on exit)."""
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception:
        pass


if __name__ == "__main__":
    keep_awake()
    main(sys.argv[1] if len(sys.argv) > 1 else CPT_DIR)
