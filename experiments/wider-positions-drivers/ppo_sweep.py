"""List, train, evaluate and summarize fixed-market wider-position PPO runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
SUITES = ("liquidity-ppo", "volatility-ppo", "liquidity-grid", "volatility-grid", "cara")
DEFAULT_OUTPUT = Path("experiments/results/wider_positions_ppo")

# These are the settings consumed by the nominal market and PPO builder.
SETTINGS = """
    num_trajectories terminal_time n_steps decision_stride tau tick_stride alpha3
    initial_wealth background_liquidity inventory_phi seed n_eval_episodes
    total_timesteps learning_rate normalise_obs periodic_width periodic_rebalance_every
    convergence_eval_every_rollouts convergence_n_eval_episodes nominal_sigma
    nominal_arrival_rate nominal_gas_cost arrival_alpha2 kernel_beta kernel_window
    liquidity_scale trade_size_notional price_impact_depth_window price_impact_min_depth
""".split()


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def make_cell(suite, level, source, settings, half_widths, reference_width, risk=None):
    objective = "net_pnl"
    if risk is not None:
        objective = "cara_utility"
    elif settings["inventory_phi"]:
        objective = "inventory_penalized_pnl"
    return {
        "suite": suite, "level": level, "source": str(source.relative_to(HERE)),
        **{k: settings[k] for k in SETTINGS},
        "objective": objective, "action_mode": "structured" if half_widths is None else "symmetric_width",
        "half_widths": half_widths, "reference_width": reference_width,
        "risk_aversion": risk, "validation_seed": settings["evaluation_seed"],
        # Reserve a fresh test stream, including for widths picked from the archive.
        "evaluation_seed": 300042,
    }


def suite_cells(suite):
    liquidity = HERE / "background-liquidity"
    volatility = HERE / "volatility"
    if suite == "liquidity-ppo":
        grid = read_json(liquidity / "ppo/sweep_config.json")
        for level in grid["background_values"]:
            reference = read_json(liquidity / f"periodic-comparison/liquidity_{level:.0f}.json")
            for seed in grid["seeds"]:
                source = liquidity / f"ppo/background_{level}/seed_{seed}/config.json"
                settings = read_json(source)
                yield make_cell(suite, level, source, settings, None,
                                reference["periodic_config"]["periodic_width"])
    elif suite == "volatility-ppo":
        grid = read_json(volatility / "ppo/summary/summary.json")["configuration"]
        references = {float(r["sigma"]): int(r["selected_half_width"])
                      for r in read_rows(volatility / "ppo/periodic_comparison/comparison.csv")}
        for sigma in grid["sigma_values"]:
            # The compact PPO snapshot records the overrides to the nominal market.
            base = read_json(volatility / f"fixed-width-bg30000/sigma_{sigma}/configuration.json")
            for seed in grid["seeds"]:
                source = volatility / f"ppo/sigma_{sigma}/seed_{seed}/config.json"
                saved = read_json(source)
                settings = base | saved["settings"] | {
                    "nominal_sigma": saved["sigma"], "seed": saved["seed"],
                    "inventory_phi": saved["inventory_phi"], "evaluation_seed": saved["validation_seed"],
                }
                yield make_cell(suite, sigma, source, settings, saved["half_widths"], references[sigma])
    elif suite == "cara":
        source = HERE / "risk-aversion/cara/config.json"
        saved = read_json(source)
        references = {float(r["risk_aversion"]): int(r["half_width_ticks"])
                      for r in read_rows(source.with_name("best_widths.csv"))}
        for risk in saved["experiment"]["risk_aversion_values"]:
            yield make_cell(suite, risk, source, saved["trainer_configuration"] | {"inventory_phi": 0},
                            saved["experiment"]["half_widths"], references[risk], risk=risk)
    else:
        if suite == "liquidity-grid":
            directory, prefix, axis = liquidity / "fixed-width", "background", "background_values"
        else:
            directory, prefix, axis = volatility / "fixed-width-bg30000", "sigma", "sigma_values"
        grid = read_json(directory / "summary.json")
        references = {float(r["parameter_value"]): int(float(r["full_width_ticks"]) / 2)
                      for r in read_rows(HERE / "overview.csv")
                      if r["run"] == str(directory.relative_to(HERE))}
        for level in grid[axis]:
            source = directory / f"{prefix}_{level}/configuration.json"
            # The periodic grids rank terminal net PnL, even though their saved
            # factory defaults include an inventory penalty.
            settings = read_json(source) | {"inventory_phi": 0.0}
            yield make_cell(suite, level, source, settings, grid["half_widths"], references[level])


def plan(suite, smoke):
    cells = []
    for name in SUITES if suite == "all" else (suite,):
        group = list(suite_cells(name))
        if smoke:
            cell = group[-1].copy()  # include the largest CARA risk
            cell.update(terminal_time=8 * cell["terminal_time"] / cell["n_steps"],
                        n_steps=8, decision_stride=4, periodic_rebalance_every=4,
                        num_trajectories=2, n_eval_episodes=2, total_timesteps=32,
                        convergence_eval_every_rollouts=1, convergence_n_eval_episodes=1)
            group = [cell]
        cells.extend(group)
    return cells


def cell_path(root, cell):
    return root / cell["suite"] / str(cell["level"]) / f"seed_{cell['seed']}"


def write_rows(path, rows):
    with NamedTemporaryFile(mode="w", dir=path.parent, newline="", delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(path)


def summarize(root, suite, cells):
    per_seed, groups = [], {}
    for cell in cells:
        directory = cell_path(root, cell)
        if read_json(directory / "config.json") != cell:
            raise ValueError(f"Training settings differ in {directory}")
        for row in read_rows(directory / "evaluation/comparison.csv"):
            per_seed.append(row)
            groups.setdefault((cell["suite"], cell["level"], row["baseline"]), []).append(row)
    summary = []
    for (name, level, baseline), rows in groups.items():
        row = {"suite": name, "level": level, "sigma": rows[0]["sigma"],
               "background_liquidity": rows[0]["background_liquidity"], "baseline": baseline,
               "half_width": rows[0]["half_width"], "n_training_seeds": len(rows),
               "evaluation_paths_per_policy": rows[0]["n_paths"], "objective": rows[0]["objective"]}
        for metric in ("ppo_mean_pnl", "periodic_mean_pnl", "pnl_gap", "ppo_mean_reward",
                       "periodic_mean_reward", "reward_gap", "ppo_ce", "periodic_ce", "ce_gap",
                       "paired_pnl_win_fraction", "ppo_mean_active_range_width_ticks"):
            values = [float(r[metric]) for r in rows if r[metric] != ""]
            row[metric] = mean(values) if values else None
        row["pnl_gap_training_seed_sd"] = stdev(float(r["pnl_gap"]) for r in rows) if len(rows) > 1 else None
        summary.append(row)
    output = root / "summary" / suite
    output.mkdir(exist_ok=True, parents=True)
    write_rows(output / "per_seed.csv", per_seed)
    write_rows(output / "comparison.csv", summary)
    print(output / "comparison.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "train", "evaluate", "summarize"))
    parser.add_argument("--suite", choices=("all", *SUITES), default="all")
    parser.add_argument("--task-index", type=int, help="Index in the selected suite's job list.")
    parser.add_argument("--count", action="store_true", help="Print only the task count for list.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--smoke-test", action="store_true", help="Run one tiny cell per selected suite.")
    cli = parser.parse_args(argv)
    cells = plan(cli.suite, cli.smoke_test)
    root = cli.output_dir / "smoke" if cli.smoke_test else cli.output_dir
    if cli.command == "list":
        if cli.count:
            print(len(cells))
            return
        for index, cell in enumerate(cells):
            print(f"{index:2d}  {cell_path(root, cell)}  sigma={cell['nominal_sigma']} "
                  f"background={cell['background_liquidity']:g} steps={cell['n_steps']} "
                  f"budget={cell['total_timesteps']} ref_half_width={cell['reference_width']}")
    elif cli.command == "summarize":
        summarize(root, cli.suite, cells)
    else:
        if cli.task_index is None or not 0 <= cli.task_index < len(cells):
            parser.error(f"--task-index must be in [0, {len(cells) - 1}]")
        from ppo_experiment import evaluate, train
        cell = cells[cli.task_index]
        directory = cell_path(root, cell)
        print(f"{cli.command} {directory}", flush=True)
        (train if cli.command == "train" else evaluate)(cell, directory)


if __name__ == "__main__":
    main()
