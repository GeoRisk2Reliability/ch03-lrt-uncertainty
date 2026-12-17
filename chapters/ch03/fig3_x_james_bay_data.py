"""Figure 3.16 - James Bay vane shear data: locations and sample autocovariance.

(a) plan view of the 35 borings (point colour = su); (b) sample autocovariance
(lag step 15 m, bandwidth 30 m, lags 0-240 m) with the fitted single
exponential and Gaussian autocovariance functions (moment method, Table 3.8).
The data are not distributed with the book (DeGroot and Baecher 1993).

Run:  python fig3_x_james_bay_data.py "path\\to\\James Bay Field Vane data.xlsx"
      (or set JAMES_BAY_DATA)
"""
import os
import sys
import numpy as np

from pysitechar.datasets import read_james_bay
from pysitechar.moment import moment_method

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def main(path):
    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    use_book_style()
    x, y, su = read_james_bay(path)
    lags, cov, npairs, fits = moment_method(x, y, su, 15, 17, 30)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"width_ratios": [1.3, 1]})
    sc = axs[0].scatter(x, y, c=su, cmap="viridis", s=40, edgecolors="k", linewidths=0.4)
    fig.colorbar(sc, ax=axs[0], label=r"$s_u$ (kPa)")
    axs[0].set_aspect("equal")
    axs[0].set_xlim(0, 1100)
    axs[0].set_ylim(0, 550)
    axs[0].set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    axs[0].set_title("(a) locations of the 35 borings", loc="left", fontsize=10)
    ax = axs[1]
    h = np.linspace(0, 240, 241)
    ax.plot(lags[1:], cov[1:], "o", color="k", mfc="none", label="sample autocovariance")
    ax.plot(0, cov[0], "s", color="k", ms=5, label="sample variance")
    for acf, ls, c in (("exponential", "-.", "C0"), ("gaussian", "-", "C3")):
        f = fits[acf]
        lab = "%s (SoF %.1f m)" % ("single exponential" if acf == "exponential" else "Gaussian", f.sof)
        ax.plot(h, f.autocovariance(h), ls, color=c, lw=1.6, label=lab)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlim(0, 250)
    ax.set_xlabel("Lag (m)")
    ax.set_ylabel(r"Autocovariance (kPa$^2$)")
    ax.legend(fontsize=7.5)
    ax.set_title("(b) moment method, lag 15 m, bandwidth 30 m", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig3_x_james_bay_data.png"))


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("JAMES_BAY_DATA")
    if not p:
        sys.exit(__doc__)
    main(p)
