"""Figure 3.2 - horizontal CPT at Keswick: cone tip resistance, quadratic trend and residuals.

The data are not distributed with the book (Jaksa et al. 1994).

Run:  python fig3_x_keswick_data.py "path\\to\\Horiz2_.txt"   (or set KESWICK_CPT_DATA)
"""
import os
import sys
import numpy as np

from pysitechar.datasets import read_keswick_cpt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def main(path):
    import matplotlib.pyplot as plt
    from pysitechar.plotting import use_book_style, save
    use_book_style()
    x, qc = read_keswick_cpt(path)
    c = np.polyfit(x, qc, 2)
    trend = np.polyval(c, x)
    print("n = %d, trend coefficients (x in mm): %s" % (len(x), c))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    axs[0].plot(x, qc, "-", color="C0", lw=0.8, label=r"$q_c$")
    axs[0].plot(x, trend, "--", color="C3", lw=1.8, label="quadratic trend")
    axs[0].set_xlabel("Horizontal distance from the embankment face, $x$ (mm)")
    axs[0].set_ylabel(r"$q_c$ (MPa)")
    axs[0].legend(fontsize=8)
    axs[0].set_title("(a)", loc="left", fontsize=10)
    axs[1].plot(x, qc - trend, "-", color="C0", lw=0.8)
    axs[1].axhline(0, color="k", lw=0.8)
    axs[1].set_xlabel("Horizontal distance from the embankment face, $x$ (mm)")
    axs[1].set_ylabel(r"Residual of $q_c$ (MPa)")
    axs[1].set_title("(b)", loc="left", fontsize=10)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig3_x_keswick_data.png"))


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("KESWICK_CPT_DATA")
    if not p:
        sys.exit(__doc__)
    main(p)
