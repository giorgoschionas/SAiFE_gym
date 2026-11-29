"""Rebuild the README's three-panel payoff figure from the saved width grids."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from periodic_width_sweep import grid_row, plot_payoff_panel, ranked_grid


HERE = Path(__file__).resolve().parent
PANELS = (
    ("volatility", "volatility/fine_grid_11552634.csv", "Midprice volatility (σ)", "20 matched batches"),
    ("background-liquidity", "background-liquidity/width_grid_11553706.csv", "Background liquidity per tick",
     "20 matched batches"),
    ("risk-aversion", "risk-aversion/cara/reward_grid.csv", "CARA risk aversion (1/token1)", "50 batches"),
)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.5), layout="constrained")
    for ax, (driver, source, title, sample) in zip(axes, PANELS):
        is_cara = driver == "risk-aversion"
        level_field = "risk_aversion" if is_cara else "parameter_value"
        with (HERE / source).open(newline="") as stream:
            rows = [grid_row(driver, r[level_field], r["half_width_ticks"], r["n_paths"], r["mean_pnl"],
                             float(r["certainty_equivalent_pnl"]) if is_cara else "")
                    for r in csv.DictReader(stream)]
        plot_payoff_panel(ax, driver, ranked_grid(rows))
        ax.set_title(title, loc="center", fontsize=13, fontweight="semibold", pad=21)
        ax.text(0.5, 1.02, f"{sample} · {rows[0]['n_paths']:,} paths per width",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color="#475569")
    fig.savefig(HERE / "payoff_curves.png", dpi=190)
    fig.savefig(HERE / "payoff_curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
