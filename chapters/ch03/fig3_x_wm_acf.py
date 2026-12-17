"""Figure 5 of Qi & Wang - Whittle-Matern autocorrelation for different nu.

rho(Delta) against the normalised separation Delta/SoF for nu = 0.5, 1.5 and
100 (MATLAB Jaksa/TestWM.m, figure WMACF2.jpg).  The script also checks the
special cases used in the text:
  nu = 0.5   -> single exponential      exp(-2 Delta/SoF)
  nu = 1.5   -> second-order Markov     (1 + 4 Delta/SoF) exp(-4 Delta/SoF)
  nu -> inf  -> Gaussian                exp(-pi (Delta/SoF)^2)

Run:  python fig3_x_wm_acf.py
"""
import os
import numpy as np

from pysitechar.noise_mle import correlation, scale_of_fluctuation

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def wm_rho(delta_over_sof, nu):
    """W-M correlation at Delta/SoF (SoF = 1)."""
    l = 1.0 / scale_of_fluctuation(1.0, "matern", nu)      # l for SoF = 1
    return correlation(delta_over_sof, l, "matern", nu)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = np.linspace(0, 2.5, 501)
    checks = {0.5: np.exp(-2 * d), 1.5: (1 + 4 * d) * np.exp(-4 * d), 100: np.exp(-np.pi * d ** 2)}
    for nu, ref in checks.items():
        err = np.max(np.abs(wm_rho(d, nu) - ref))
        print("nu = %-5g max |rho_WM - special case| = %.1e" % (nu, err))

    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    use_book_style()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for nu, ls in ((0.5, "--"), (1.5, "-."), (100, "-")):
        ax.plot(d, wm_rho(d, nu), ls, lw=2, label=r"$\nu$ = %g" % nu)
    ax.set_xlabel(r"Normalised separation distance, $\Delta$/SoF")
    ax.set_ylabel(r"Autocorrelation coefficient, $\rho$")
    ax.set_xlim(0, 2.5)
    ax.set_ylim(0, 1.02)
    ax.legend(title=None)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig3_x_wm_acf.png"))


if __name__ == "__main__":
    main()
