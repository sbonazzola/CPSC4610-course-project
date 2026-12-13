"""Figures 2 to 5 (Figure 1 is drawn by hand)."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FuncFormatter, PercentFormatter

from strategic import bound, landscape

matplotlib.use("Agg")  # no window, just save files

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
DARK, GREY, LIGHT_GREY, SHADE = "#191919", "#666666", "#8a8a8a", "#f2f2f2"

plt.rcParams.update({
    "figure.figsize": (10, 5.4), "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight", "font.size": 15, "axes.labelsize": 15,
    "axes.labelcolor": GREY, "axes.edgecolor": "#cccccc", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.9, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "text.color": DARK,
    "lines.linewidth": 2.5, "lines.markersize": 8, "legend.frameon": False,
    "legend.fontsize": 12.5,
})


def save(fig, name):
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)


def points(value, _):
    """Tick labels in accuracy points."""
    p = value * 100
    return f"{p:,.0f}" if p >= 1 else f"{p:.2g}"


def log_m_axis(ax, lo, hi):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v:,.0f}"))
    ax.grid(True, which="major")
    ax.grid(False, which="minor")
    ax.set_xlabel("Training samples m (log scale)")


def figure2(rows, delta):
    """Figure 2. 95th percentile gap vs both bounds."""
    fig, ax = plt.subplots()
    lo, hi = rows[0]["m"] * 0.8, rows[-1]["m"] * 1.25
    m_fine = np.geomspace(lo, hi, 300)

    m_useful = bound.samples_needed(bound.epsilon_hardt, 1, delta)
    ax.axvspan(lo, m_useful, color=SHADE, zorder=0, linewidth=0)
    ax.text(lo * 1.15, 0.55, f"Hardt et al.'s bound\nsays nothing below\nm = {m_useful:,}",
            fontsize=12, color=GREY, va="top")

    ax.plot(m_fine, bound.epsilon_hardt(m_fine, delta), color=DARK, linewidth=2.2,
            label="Hardt et al. bound")
    ax.plot(m_fine, bound.epsilon_dkw(m_fine, delta), color=GREEN, linewidth=2.8,
            label="DKW bound")
    rows = [r for r in rows if r["q95_gap"] > 0]
    ax.plot([r["m"] for r in rows], [r["q95_gap"] for r in rows], color=BLUE, marker="o",
            markeredgecolor="white", markeredgewidth=1.5, label="actual gap (95th percentile)",
            zorder=3)

    # ratio arrows (Hardt's at 10,000 because at 1,000 it's off the plot)
    for m, name in [(1_000, "dkw"), (10_000, "hardt")]:
        r = next(r for r in rows if r["m"] == m)
        top, gap = r[f"epsilon_{name}"], r["q95_gap"]
        ax.annotate("", xy=(m, top), xytext=(m, gap),
                    arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.3))
        y_text = np.sqrt(top * gap) if name == "dkw" else top / 2.6
        ax.text(m * 1.12, y_text, f"×{r[f'{name}_over_q95']:.0f}", fontsize=15,
                color=DARK, va="center", fontweight="bold")

    for value, text in [(bound.epsilon_hardt(hi, delta), "Hardt et al."),
                        (bound.epsilon_dkw(hi, delta), "DKW"),
                        (rows[-1]["q95_gap"], "actual")]:
        ax.text(hi * 1.06, value, text, fontsize=13, color=DARK, va="center")

    log_m_axis(ax, lo, hi)
    ax.set_yscale("log")
    ax.set_ylim(2e-4, 1.0)
    ax.yaxis.set_major_formatter(FuncFormatter(points))
    ax.set_ylabel("Gap to the best cutoff\n(accuracy points, log scale)")
    ax.legend(loc="lower left")
    save(fig, "fig2_gap_vs_bounds")


def figure3(cutoffs, acc, z, race):
    """Figure 3. Accuracy of every cutoff vs share of reviews rejected."""
    fig, ax = plt.subplots()
    z = np.sort(z)

    def share(k):
        return np.searchsorted(z, k, side="right") / len(z) * 100

    ax.plot(share(cutoffs), acc * 100, color=BLUE, linewidth=1.8)

    best_x, run_x = share(race["best"]["cutoff"]), share(race["runner_up"]["cutoff"])
    best_y, run_y = race["best"]["accuracy"] * 100, race["runner_up"]["accuracy"] * 100
    ax.axvspan(min(best_x, run_x), max(best_x, run_x), color=SHADE, zorder=0, linewidth=0)
    between = race["sd"]**2 + race["deficit"]**2
    ax.text((best_x + run_x) / 2, 62.25, f"{between:.0%} of reviews lie\nbetween the two cutoffs",
            ha="center", va="bottom", fontsize=12.5, color=GREY)

    # bracket for D
    ax.hlines(best_y, best_x, run_x + 4, color=LIGHT_GREY, linestyle=":", linewidth=1.3)
    ax.annotate("", xy=(run_x + 4, run_y), xytext=(run_x + 4, best_y),
                arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.3))
    ax.text(run_x + 5, (best_y + run_y) / 2, f"D = {race['deficit'] * 100:.2f} points",
            fontsize=13, va="center", color=DARK)

    ax.plot([best_x, run_x], [best_y, run_y], linestyle="none", marker="o", color=DARK,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    for x, y, name in [(best_x, best_y, "best cutoff"), (run_x, run_y, "runner-up")]:
        ax.text(x, best_y + 0.18, f"{name}\n{y:.1f}%", ha="center", va="bottom", fontsize=13)

    ax.set_xlim(5, 75)
    ax.set_ylim(62, 66.9)
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Cutoff, as the share of reviews it rejects")
    ax.set_ylabel(f"Accuracy on all {len(z):,} reviews")
    save(fig, "fig3_landscape")


def figure4(real_rows, smooth_rows, real_race, smooth_race):
    """Figure 4. Share of runs that learn the runner-up, simulation vs model."""
    fig, ax = plt.subplots()
    m_all = [r["m"] for r in real_rows + smooth_rows]
    lo, hi = min(m_all) * 0.8, max(m_all) * 1.25
    m_fine = np.geomspace(lo, hi, 300)

    ax.axhline(5, color=LIGHT_GREY, linestyle=":", linewidth=1.3)
    ax.text(hi / 1.08, 5.8, "5%", fontsize=12.5, color=GREY, ha="right", va="bottom")

    handles = []
    for rows, race, colour, marker, name, label_at in [
            (real_rows, real_race, BLUE, "o", "review data", (2_600, 17)),
            (smooth_rows, smooth_race, ORANGE, "s", "smoothed data", (55_000, 29))]:
        (line,) = ax.plot(m_fine, landscape.p_wrong(race, m_fine) * 100, color=colour,
                          linewidth=2.5)
        (dots,) = ax.plot([r["m"] for r in rows], [r["p_wrong_observed"] * 100 for r in rows],
                          linestyle="none", marker=marker, color=colour,
                          markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        handles.append((line, dots))
        ax.text(*label_at, name, fontsize=13, color=DARK,
                ha="right" if name == "review data" else "left")
        # triangle where the model reaches 5%
        m95 = landscape.samples_for(race, 0.05)
        ax.plot([m95], [5], marker="v", color=colour, markersize=10, zorder=4)
        ax.text(m95, -1.3, f"{m95 / 1000:,.0f}k", ha="center", va="top", fontsize=12, color=DARK)

    ax.legend(handles, ["review data", "smoothed data"],
              handler_map={tuple: HandlerTuple(ndivide=None)}, loc="upper right", fontsize=12)
    ax.text(hi / 1.08, 41, "lines: model\nmarkers: simulation",
            fontsize=12, color=GREY, ha="right", va="top")

    log_m_axis(ax, lo, hi)
    ax.set_ylim(-7, 55)
    ax.set_yticks(range(0, 51, 10))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Runs that learn the\nrunner-up cutoff")
    save(fig, "fig4_race")


def figure5(rows, race, a, f, z2_mean):
    """Figure 5. Mean gap on the smoothed data, simulation vs model."""
    fig, ax = plt.subplots()
    lo, hi = rows[0]["m"] * 0.8, rows[-1]["m"] * 1.25
    m_fine = np.geomspace(lo, hi, 300)
    race_part = landscape.p_wrong(race, m_fine) * race["deficit"]
    cube_root_part = z2_mean * landscape.cube_root_scale(m_fine, a, f)

    ax.plot(m_fine, race_part, color=LIGHT_GREY, linestyle="--", linewidth=2, label="race term")
    ax.plot(m_fine, cube_root_part, color=LIGHT_GREY, linestyle=":", linewidth=2.6,
            label="cube-root term")
    ax.plot(m_fine, race_part + cube_root_part, color=DARK, linewidth=2.2, label="model (sum)")
    ax.plot([r["m"] for r in rows], [r["mean_gap"] for r in rows], linestyle="none",
            marker="o", color=BLUE, markeredgecolor="white", markeredgewidth=1.5,
            label="simulation", zorder=3)

    ax.text(7e3, z2_mean * landscape.cube_root_scale(7e3, a, f) / 3.2, "cube-root",
            fontsize=13, color=GREY, va="top")
    ax.text(300, landscape.p_wrong(race, 300) * race["deficit"] * 1.25, "race", fontsize=13,
            color=GREY, va="bottom")

    log_m_axis(ax, lo, hi)
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 5e-2)
    ax.yaxis.set_major_formatter(FuncFormatter(points))
    ax.set_ylabel("Mean gap to the best cutoff\n(accuracy points, log scale)")
    ax.legend(loc="lower left", fontsize=12)
    save(fig, "fig5_two_regimes")
