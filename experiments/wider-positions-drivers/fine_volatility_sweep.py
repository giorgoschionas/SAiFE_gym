"""Run and resume a matched-batch periodic LP sweep over a single market driver."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# Support direct script execution and imports from the experiment package.
if __package__:
    from . import periodic_width_sweep as periodic
else:
    import periodic_width_sweep as periodic


SIGMAS = periodic.VOLATILITY_LEVELS
WIDTHS = tuple(range(10, 36))
BATCH_SEEDS = tuple(200042 + periodic.BATCH_SEED_STRIDE * i for i in range(20))
PATHS_PER_BATCH = 100
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 98765


def market_grid(driver):
    """List fixed-market settings; informed-flow tuples also carry alpha3."""
    if driver == "volatility":
        return [(s, 30_000.0) for s in SIGMAS], WIDTHS
    if driver == "background-liquidity":
        return [(0.07, level) for level in periodic.LIQUIDITY_LEVELS], periodic.LIQUIDITY_WIDTHS
    if driver == "informed-flow":
        return [(0.03, 30_000.0, a) for a in periodic.ALPHA3_LEVELS], periodic.ALPHA3_WIDTHS
    raise ValueError(f"Unknown market driver: {driver}")


def read_batch(path, seed, driver="volatility", paths_per_batch=None):
    """Check matching path identities before reducing one batch to cell means."""
    markets, widths = market_grid(driver)
    paths_per_batch = PATHS_PER_BATCH if paths_per_batch is None else paths_per_batch
    pnl = np.full((len(markets), len(widths), paths_per_batch), np.nan)
    market_index = {market: i for i, market in enumerate(markets)}
    width_index = {width: i for i, width in enumerate(widths)}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            market = float(row["sigma"]), float(row["background_liquidity"])
            if driver == "informed-flow":
                market += (float(row["alpha3"]),)
            width = int(row["half_width_ticks"])
            trajectory, value = int(row["path"]), float(row["pnl"])
            if (int(row["episode_seed"]) != seed or market not in market_index or width not in width_index
                    or not 0 <= trajectory < paths_per_batch or not np.isfinite(value)):
                raise ValueError(f"Invalid observation in {path}: {row}")
            index = (market_index[market], width_index[width], trajectory)
            if not np.isnan(pnl[index]):
                raise ValueError(f"Duplicate path {trajectory} at market {market}, width {width} in {path}")
            pnl[index] = value
    if np.isnan(pnl).any():
        raise ValueError(f"Incomplete matched batch in {path}")
    return pnl.mean(axis=-1)


def peak_statistics(batch_means, widths, draws, bootstrap_seed):
    """Axes are batch, ordered market level, increasing half-width."""
    widths = np.asarray(widths)
    n_batches, n_levels, n_widths = batch_means.shape
    # One draw resamples whole batches jointly across all markets and widths.
    rng = np.random.default_rng(bootstrap_seed)
    counts = rng.multinomial(n_batches, np.full(n_batches, 1 / n_batches), size=draws)
    draw_means = (counts @ batch_means.reshape(n_batches, -1)) / n_batches
    draw_peaks = widths[draw_means.reshape(draws, n_levels, n_widths).argmax(axis=-1)]
    pooled_peaks = widths[batch_means.mean(axis=0).argmax(axis=-1)]
    batch_peaks = widths[batch_means.argmax(axis=-1)]
    return pooled_peaks, batch_peaks, draw_peaks


def strictly_increasing(peaks):
    return np.all(np.diff(peaks, axis=-1) > 0, axis=-1)


def write_analysis(directory, batch_means, driver, levels, widths, batch_seeds=None, paths_per_batch=None):
    batch_seeds = BATCH_SEEDS if batch_seeds is None else batch_seeds
    paths_per_batch = PATHS_PER_BATCH if paths_per_batch is None else paths_per_batch
    parameter = periodic.PARAMETERS[driver]
    pooled, by_batch, bootstrap = peak_statistics(batch_means, widths, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED)
    batch_strict, bootstrap_strict = strictly_increasing(by_batch), strictly_increasing(bootstrap)
    score = batch_means.mean(axis=0)
    rows = [periodic.grid_row(driver, level, width, len(batch_seeds) * paths_per_batch,
                              score[i, j], bootstrap_fraction=float(np.mean(bootstrap[:, i] == width)))
            for i, level in enumerate(levels) for j, width in enumerate(widths)]
    if driver == "informed-flow":
        # The same bootstrap batch weights apply to every alpha3 and width.
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        n_batches = len(batch_means)
        weights = rng.multinomial(n_batches, np.full(n_batches, 1 / n_batches),
                                  size=BOOTSTRAP_DRAWS) / n_batches
        draws = (weights @ batch_means.reshape(n_batches, -1)).reshape((-1, *score.shape))
        reference_width = 20 if 20 in widths else widths[0]
        reference_index = list(widths).index(reference_width)
        comparisons = {
            "mean_pnl": (score, draws),
            "pnl_difference_vs_alpha3_zero": (score - score[:1], draws - draws[:, :1]),
            "pnl_difference_vs_reference_width":
                (score - score[:, reference_index, None], draws - draws[:, :, reference_index, None]),
        }
        width_effect, width_draws = comparisons["pnl_difference_vs_reference_width"]
        comparisons["change_in_width_advantage_vs_alpha3_zero"] = (
            width_effect - width_effect[:1], width_draws - width_draws[:, :1],
        )
        for name, (estimate, samples) in comparisons.items():
            low, high = np.quantile(samples, [0.025, 0.975], axis=0)
            for index, row in enumerate(rows):
                i, j = divmod(index, len(widths))
                row[name] = float(estimate[i, j])
                row[name + "_ci_low"] = float(low[i, j])
                row[name + "_ci_high"] = float(high[i, j])
                row["reference_half_width_ticks"] = reference_width
    grid = periodic.ranked_grid(rows)
    periodic.write_grid(directory / "width_grid.csv", grid)
    periodic.plot_widths({driver: grid}, directory / "width_curves.png")
    with (directory / "batch_peaks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        precision = ".3f" if driver == "volatility" else "g"
        columns = [f"half_width_{parameter}_{level:{precision}}" for level in levels]
        writer.writerow(["episode_seed", *columns, "strictly_increasing"])
        for seed, peaks, strict in zip(batch_seeds, by_batch, batch_strict):
            writer.writerow([seed, *peaks, bool(strict)])
    summary = {
        parameter: list(levels), "pooled_peak_half_widths": pooled.tolist(),
        "pooled_strictly_increasing": bool(strictly_increasing(pooled)),
        "batches": len(by_batch), "strict_batches": int(batch_strict.sum()),
        "strict_batch_fraction": float(batch_strict.mean()),
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": len(bootstrap),
        "strict_bootstrap_draws": int(bootstrap_strict.sum()),
        "strict_bootstrap_fraction": float(bootstrap_strict.mean()),
        "bootstrap_fraction_increasing_by_adjacent_pair": (np.diff(bootstrap, axis=1) > 0).mean(axis=0).tolist(),
        "bootstrap_fraction_nondecreasing": float(np.all(np.diff(bootstrap, axis=1) >= 0, axis=1).mean()),
        "bootstrap_fraction_last_wider_than_first": float(np.mean(bootstrap[:, -1] > bootstrap[:, 0])),
        "uncertainty": "95% pointwise paired batch-bootstrap intervals; selected maxima have selection bias. "
                       "Bootstrap peak frequencies are not probabilities of a population optimum.",
        "tie_rule": "Choose the smallest half-width attaining the maximum mean net PnL.",
    }
    (directory / "peak_order.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Pooled peak half-widths {pooled.tolist()} in {parameter} order {list(levels)}.\n"
          f"Strict ordering in {batch_strict.sum()}/{len(by_batch)} observed batches and "
          f"{bootstrap_strict.sum()}/{len(bootstrap)} paired bootstrap resamples "
          f"({bootstrap_strict.mean():.1%}).", flush=True)


def run(directory, workers, driver="volatility", *, batch_seeds=None, paths_per_batch=None):
    batch_seeds = BATCH_SEEDS if batch_seeds is None else tuple(batch_seeds)
    paths_per_batch = PATHS_PER_BATCH if paths_per_batch is None else paths_per_batch
    markets, widths = market_grid(driver)
    level_index = {"volatility": 0, "background-liquidity": 1, "informed-flow": 2}[driver]
    levels = [market[level_index] for market in markets]
    config, _, _, _ = periodic.sweep_defaults(driver)
    config.update(nominal_sigma=markets[0][0], background_liquidity=markets[0][1],
                  tau=max(config["tau"], max(widths)), num_trajectories=paths_per_batch,
                  n_eval_episodes=1, evaluation_seed=batch_seeds[0])
    settings = {"base_environment": config, periodic.PARAMETERS[driver]: levels, "half_width_ticks": list(widths),
                "batch_seeds": list(batch_seeds), "policy": "PeriodicRebalanceAgent", "objective": "mean_net_pnl"}
    batches = directory / "batches"
    with periodic.lock_run_directory(directory, resume=True), TemporaryDirectory(dir=directory) as scratch:
        batches.mkdir(exist_ok=True)
        work = Path(scratch)
        config_path = directory / "config.json"
        if config_path.exists():
            if json.loads(config_path.read_text()) != settings:
                raise ValueError(f"Sweep configuration differs from {config_path}")
        else:
            if any(batches.glob("*.csv")):
                raise ValueError(f"Missing {config_path} for saved batches")
            (work / "config.json").write_text(json.dumps(settings, indent=2) + "\n")
            (work / "config.json").replace(config_path)

        means = []
        for number, seed in enumerate(batch_seeds, start=1):
            path = batches / f"seed_{seed}.csv"
            if path.exists():
                print(f"Loading batch {number}/{len(batch_seeds)} from {path}", flush=True)
                means.append(read_batch(path, seed, driver, paths_per_batch))
            else:
                print(f"Simulating batch {number}/{len(batch_seeds)} with seed {seed}", flush=True)
                periodic.simulate(driver, dict(config, evaluation_seed=seed), levels, widths, workers, work)
                raw = work / "path_pnl.csv"
                means.append(read_batch(raw, seed, driver, paths_per_batch))
                raw.replace(path)
        write_analysis(work, np.stack(means), driver, levels, widths, batch_seeds, paths_per_batch)
        artifacts = ["width_grid.csv", "width_curves.png", "batch_peaks.csv", "peak_order.json"]
        if driver == "informed-flow":
            artifacts.append("width_curves.pdf")
        for artifact in artifacts:
            (work / artifact).replace(directory / artifact)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", choices=("volatility", "background-liquidity", "informed-flow"), default="volatility")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batches", type=int, default=len(BATCH_SEEDS))
    parser.add_argument("--paths-per-batch", type=int, default=PATHS_PER_BATCH)
    args = parser.parse_args()
    if args.workers < 1 or args.batches < 2 or args.paths_per_batch < 1:
        parser.error("workers and paths must be positive; use at least two batches")
    seeds = tuple(BATCH_SEEDS[0] + periodic.BATCH_SEED_STRIDE * i for i in range(args.batches))
    run(args.output_dir, args.workers, args.driver, batch_seeds=seeds, paths_per_batch=args.paths_per_batch)


if __name__ == "__main__":
    main()
