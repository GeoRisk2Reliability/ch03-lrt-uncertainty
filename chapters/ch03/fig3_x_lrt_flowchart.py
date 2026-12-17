"""Figure 3.5 - flowchart of the LRT-based method for CIs and CRs of random field parameters.

Horizontal layout as in the original manuscript: Start -> four steps -> End in
one row, 6 in wide (the text width), so it prints unscaled at 8-8.5 pt.

Run:  python fig3_x_lrt_flowchart.py
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

STEPS = [
    ("1  MLE",
     "Estimate all random\nfield parameters by\nMLE; note ln $L_{max}$"),
    ("2  Grid",
     "Choose a grid of values\nof the parameter(s) of\ninterest around the\nMLE, wide enough to\nreach the threshold"),
    ("3  Profile likelihood",
     "At each grid value,\nmaximise ln $L$ over the\nother parameters\n(Eq. 3.9) from several\nstarts; keep the highest"),
    ("4  CI or CR",
     "Keep the values with\nln $L_{max} - l_p$ below 1.92\n(one parameter) or 3.00\n(two; Eq. 3.11); report\nopen bounds as 0 or $\\infty$"),
]
TITLE_FS, BODY_FS, TERM_FS = 8.5, 7.8, 8.5
W, H = 6.0, 0.98
TERM_W, TERM_H, ARROW = 0.40, 0.28, 0.12


def main():
    from pysitechar.plotting import use_book_style
    use_book_style()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    cy = H / 2
    box_w = (W - 2 * TERM_W - 5 * ARROW - 0.02) / len(STEPS)
    box_h = H - 0.06

    def term(x0, text):
        ax.add_patch(FancyBboxPatch((x0, cy - TERM_H / 2), TERM_W, TERM_H,
                                    boxstyle="round,pad=0,rounding_size=0.14", fc="white", ec="k", lw=0.9))
        ax.text(x0 + TERM_W / 2, cy, text, ha="center", va="center", fontsize=TERM_FS)
        return x0 + TERM_W

    def arrow(x0):
        ax.annotate("", xy=(x0 + ARROW, cy), xytext=(x0, cy),
                    arrowprops=dict(arrowstyle="-|>", lw=0.9, color="k", shrinkA=0, shrinkB=0,
                                    mutation_scale=8))
        return x0 + ARROW

    x = term(0.01, "Start")
    for title, body in STEPS:
        x = arrow(x)
        ax.add_patch(FancyBboxPatch((x, cy - box_h / 2), box_w, box_h, boxstyle="square,pad=0",
                                    fc="#F2F2F0", ec="k", lw=0.9))
        ax.text(x + box_w / 2, cy + box_h / 2 - 0.1, title, ha="center", va="center",
                fontsize=TITLE_FS, fontweight="bold")
        ax.text(x + box_w / 2, cy + box_h / 2 - 0.2, body, ha="center", va="top", fontsize=BODY_FS,
                linespacing=1.25)
        x += box_w
    x = arrow(x)
    term(x, "End")
    fig.savefig(os.path.join(OUT, "fig3_x_lrt_flowchart.png"), dpi=300)
    plt.close(fig)
    print("saved", os.path.join(OUT, "fig3_x_lrt_flowchart.png"), "(%.2f x %.2f in)" % (W, H))


if __name__ == "__main__":
    main()
