"""Figure 7 of Qi & Wang - curve fitting in the moment method, Keswick CPT.

(a) Sample autocorrelation coefficients and fitted ACFs (measurement error
    ignored); (b) sample autocovariance and fitted autocovariance functions
    (measurement error considered) - MATLAB Jaksa/MainMoment3.m (figures 3-4);
(c) why MLE with a wrong ACF gives a very different SoF: a W-M ACF
    (SoF = 200 mm, nu = 1.5, as in the manuscript figure) and the single exponential
    and Gaussian ACFs that pass through its values at 0 and 10 mm
    (MATLAB Jaksa/TestWM2.m; its legend and fitted values are for nu = 1.5).

Uses the results of tab3_2_keswick.py (run it first).

Run:  python fig3_x_keswick_moment.py [--nu 1.5]
"""
import os
import json
import argparse
import numpy as np

from pysitechar.noise_mle import correlation, scale_of_fluctuation

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def wrong_model_fits(nu, sof=200.0, d1=10.0):
    """SoF of the Exp and Gaussian ACFs through (0, 1) and (d1, rho_WM(d1))."""
    l = sof / scale_of_fluctuation(1.0, "matern", nu)
    r = float(correlation(d1, l, "matern", nu))
    return l, r, -2 * d1 / np.log(r), np.sqrt(np.pi) * d1 / np.sqrt(-np.log(r))


def main(nu):
    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    use_book_style()
    r = json.load(open(os.path.join(OUT, "tab3_2_keswick.json")))
    m = r["moment"]
    lags = np.array(m["lags"])
    cov = np.array(m["autocov"])
    c0 = m["var"]
    h = np.linspace(0, lags[-1], 1401)
    names = {"exponential": "single exponential", "gaussian": "Gaussian", "matern": "W-M"}
    styles = {"exponential": ("-", "C0"), "gaussian": ("--", "C3"), "matern": ("-.", "C2")}

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    # (a) error ignored
    ax = axs[0]
    ax.plot(lags[1:], cov[1:] / c0, "o", ms=3, mfc="none", color="0.4", label="Sample")
    for acf, g in m["ignored"].items():
        ls, c = styles[acf]
        ax.plot(h, correlation(h, g["l"], acf, g["nu"]), ls, color=c, lw=1.8,
                label="%s (SoF %.0f mm, SSE %.2f)" % (names[acf], g["sof"], g["resnorm"]))
    ax.set_xlabel("Separation distance (mm)")
    ax.set_ylabel("Autocorrelation coefficient")
    ax.set_ylim(-0.4, 1.02)
    ax.legend(fontsize=7.5)
    ax.set_title("(a) measurement error ignored", loc="left", fontsize=10)
    # (b) error considered
    ax = axs[1]
    ax.plot(lags[1:], cov[1:], "o", ms=3, mfc="none", color="0.4", label="Sample")
    ax.plot(0, c0, "s", color="k", ms=5, label="Sample variance (lag 0)")
    for acf, g in m["considered"].items():
        ls, c = styles[acf]
        rho = correlation(h, g["l"], acf, g.get("nu"))
        lab = "%s (SoF %.0f mm, SSE %.4f)" % (names[acf], g["sof"], g["resnorm"])
        if acf == "matern":
            lab = r"W-M ($\nu\to\infty$: Gaussian)"
        ax.plot(h, g["var_iv"] * rho, ls, color=c, lw=1.8, label=lab)
    ax.set_xlabel("Separation distance (mm)")
    ax.set_ylabel(r"Autocovariance (MPa$^2$)")
    ax.legend(fontsize=7.5)
    ax.set_title("(b) measurement error considered", loc="left", fontsize=10)
    # (c) wrong model
    ax = axs[2]
    l, r10, sof_e, sof_g = wrong_model_fits(nu)
    d = np.linspace(0, 100, 401)
    ax.plot(d, correlation(d, l, "matern", nu), "-", color="C2", lw=2,
            label=r"W-M ACF (SoF 200 mm, $\nu$ = %g)" % nu)
    ax.plot([0, 10], [1, r10], "ok", label="Points used for fitting")
    ax.plot(d, np.exp(-2 * d / sof_e), "--", color="C0", lw=1.8,
            label="Single exponential (SoF %.0f mm)" % sof_e)
    ax.plot(d, np.exp(-np.pi * (d / sof_g) ** 2), "-.", color="C3", lw=1.8,
            label="Gaussian (SoF %.0f mm)" % sof_g)
    ax.set_xlabel("Separation distance (mm)")
    ax.set_ylabel("Autocorrelation coefficient")
    ax.set_xlim(0, 100)
    ax.legend(fontsize=7.5)
    ax.set_title("(c) fitting a wrong ACF at small lags", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig3_x_keswick_moment.png"))
    print("(c) nu = %g: rho(10 mm) = %.4f, SoF exp = %.0f mm, SoF Gau = %.0f mm"
          % (nu, r10, sof_e, sof_g))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nu", type=float, default=1.5)
    main(ap.parse_args().nu)
