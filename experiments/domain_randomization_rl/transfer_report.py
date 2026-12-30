"""Render the paired sweep results as a small, dependency-free Markdown report."""


SCOPES = {
    "nominal": "Nominal point",
    "in_support_non_nominal": "Other in-range markets",
    "in_distribution": "All in-range markets",
    "out_of_support": "All outside markets",
    "sigma_only_stress": "Only volatility outside",
    "arrival_only_stress": "Only arrivals outside",
    "stress": "Joint stress",
    "sigma_below_support": "Volatility below range, all arrivals",
    "sigma_above_support": "Volatility above range, all arrivals",
}


def render_report(transfer, gaps, config):
    data = {(row["scope"], row["metric"]): row for row in transfer}
    labels = SCOPES.copy()
    if "out_of_support" not in {row["scope"] for row in transfer}:
        labels.update(in_distribution="In-distribution grid", stress="Stress grid")
    scopes = [key for key in labels if (key, "mean_reward") in data]
    level = f'{transfer[0]["confidence_level"]:.1%}'.replace(".0%", "%")
    seeds = transfer[0]["n_training_seeds"]
    descriptive = transfer[0]["interval_scope"] == "descriptive_only"
    if descriptive:
        level = f"descriptive {level}"
    lines = [
        "# Paired PPO comparison",
        "",
        f"Each gap is randomized minus nominal PPO, paired across {seeds} training seeds. "
        "Each market gets equal weight. Reward is PnL after gas minus the inventory penalty.",
        "",
    ]
    if descriptive:
        lines.extend([
            "**Legacy seeds.** Consecutive training seeds reuse simulator random streams "
            "across components. Treat all bootstrap intervals and standard errors in this "
            "sweep as descriptive only. Use the paired seed protocol for independent replicates.",
            "",
        ])
    lines.extend([
        "## Reward per path",
        "",
        f"| Markets | Cells | Periodic | Cash | Nominal PPO | Randomized PPO | Gap | {level} interval | + / tie / − seeds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for scope in scopes:
        row = data[scope, "mean_reward"]
        lines.append(
            f'| {labels[scope]} | {row["n_regimes"]} | {row["periodic_mean"]:.2f} | '
            f'{row["cash_mean"]:.2f} | {row["nominal_mean"]:.2f} | '
            f'{row["domain_randomized_mean"]:.2f} | {row["mean_gap"]:+.2f} | '
            f'[{row["gap_ci_lower"]:+.2f}, {row["gap_ci_upper"]:+.2f}] | '
            f'{row["seeds_positive"]} / {row["seeds_tied"]} / {row["seeds_negative"]} |'
        )
    lines.extend(["", "Intervals resample training seeds with evaluation paths held fixed. "
                  "A gap interval spanning zero leaves the direction uncertain. "
                  "Pooled rows overlap their subgroups."])
    outside = data.get(("out_of_support", "mean_reward"))
    if outside:
        lines.extend([
            "",
            "The rows for volatility below range, only arrivals outside, and volatility above "
            "range partition the outside markets. The two volatility rows include the corners. "
            "Treat subgroup and per-market intervals as descriptive.",
            "",
            "Leaving out one training pair at a time gives outside-market mean gaps from "
            f'{outside["leave_one_out_min_gap"]:+.2f} to {outside["leave_one_out_max_gap"]:+.2f}. '
            "See [individual training pairs](training_seed_pairs.csv).",
        ])
    gas = config.get("nominal_gas_cost", 0)
    if outside and gas > 0:
        lines.extend([
            "",
            f'One paid rebalance costs {gas:g}. The mean reward gap outside the training ranges '
            f'is equivalent to {outside["mean_gap"] / gas:+.2f} gas charges per path '
            f'with a {level} interval of [{outside["gap_ci_lower"] / gas:+.2f}, '
            f'{outside["gap_ci_upper"] / gas:+.2f}].',
        ])
    lines.extend(["", "## Reward gap by volatility and baseline arrival rate", ""])
    cells = {}
    for row in gaps:
        if row["comparison"] == "domain_randomized_vs_nominal":
            key = (row["sigma"], row["arrival_rate"])
            cells.setdefault(key, []).append(f'{row["mean_gap_across_training_seeds"]:+.2f}')
    rates = sorted({rate for _, rate in cells})
    lines.append("| σ / α₁ | " + " | ".join(f"{rate:g}" for rate in rates) + " |")
    lines.append("| --- |" + " ---: |" * len(rates))
    for sigma in sorted({sigma for sigma, _ in cells}):
        values = [" / ".join(cells.get((sigma, rate), ["—"])) for rate in rates]
        lines.append(f"| {sigma:g} | " + " | ".join(values) + " |")
    if any(len(values) > 1 for values in cells.values()):
        lines.extend(["", "Repeated coordinates show the in-distribution grid first and the stress grid second."])

    responses = []
    for axis, label in (("sigma", "Volatility"), ("arrival_rate", "Arrivals")):
        scope = f"{axis}_high_minus_low"
        if (scope, "mean_reward") not in data:
            continue
        values = [r[axis] for r in gaps if r["evaluation_set"] == "in_distribution"]
        shift = f"{label} {min(values):g} → {max(values):g}"
        for metric, title in (
            ("mean_active_width_ticks", "Active width in ticks"),
            ("agent_hold_decision_fraction", "Hold fraction"),
            ("never_deployed_fraction", "Undeployed fraction"),
            ("mean_reward", "Reward"),
        ):
            row = data.get((scope, metric))
            if row:
                responses.append(
                    f'| {shift} | {title} | {row["nominal_mean"]:+.3f} | '
                    f'{row["domain_randomized_mean"]:+.3f} | {row["mean_gap"]:+.3f} | '
                    f'[{row["gap_ci_lower"]:+.3f}, {row["gap_ci_upper"]:+.3f}] |'
                )
    if responses:
        lines.extend([
            "", "## How decisions change within the training ranges", "",
            "Each change compares the highest and lowest tested in-range values while holding "
            "the other market parameter fixed, then averages across those comparisons. "
            "Check deployment alongside width because an inactive policy has zero reported width.",
            "",
            f"| Market change | Metric | Nominal change | Randomized change | Difference | {level} interval |",
            "| --- | --- | ---: | ---: | ---: | ---: |", *responses,
        ])

    if outside:
        lines.extend([
            "", "## Outside the training ranges", "",
            "The worst reward takes each policy's lowest market mean within each seed. "
            "Change from nominal subtracts each policy's own nominal point before comparison.",
            "",
            f"| Metric | Nominal | Randomized | Gap | {level} interval |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for metric, label in (
            ("reward_change_from_nominal", "Reward change from nominal"),
            ("worst_regime_reward", "Worst reward"),
            ("mean_pnl", "PnL"),
            ("mean_inventory_penalty", "Inventory penalty"),
            ("mean_fee_income", "Fee income"),
            ("mean_gas_spend", "Gas spent"),
            ("mean_active_width_ticks", "Active width in ticks"),
            ("mean_rebalances", "Rebalances after deployment"),
            ("never_deployed_fraction", "Fraction never deployed"),
            ("agent_hold_decision_fraction", "Fraction of decisions to hold"),
            ("history_action_change_fraction", "Fraction changed by neutralizing history"),
        ):
            row = data.get(("out_of_support", metric))
            if row is not None:
                lines.append(
                    f'| {label} | {row["nominal_mean"]:.3f} | {row["domain_randomized_mean"]:.3f} | '
                    f'{row["mean_gap"]:+.3f} | [{row["gap_ci_lower"]:+.3f}, {row["gap_ci_upper"]:+.3f}] |'
                )
        probe = data.get(("out_of_support", "same_state_action_disagreement_fraction"))
        if probe:
            lines.extend([
                "",
                f'The agents chose different commands on {probe["nominal_mean"]:.1%} of nominal-policy '
                f'states and {probe["domain_randomized_mean"]:.1%} of randomized-policy states. '
                "The comparison ignores unused offsets on holds.",
            ])
    if "history_minus_snapshot_gap" in transfer[0]:
        lines.extend([
            "", "## History control", "",
            "Subtract the snapshot reward gap from the market-history reward gap within each seed.",
            "", f"| Markets | Snapshot gap | History gap | Difference | {level} interval |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for scope in scopes:
            row = data[scope, "mean_reward"]
            lines.append(
                f'| {labels[scope]} | {row["snapshot_gap"]:+.2f} | {row["mean_gap"]:+.2f} | '
                f'{row["history_minus_snapshot_gap"]:+.2f} | '
                f'[{row["interaction_ci_lower"]:+.2f}, {row["interaction_ci_upper"]:+.2f}] |'
            )
        if outside:
            lines.extend([
                "",
                "Across the outside markets, adding history changed nominal reward from "
                f'{outside["snapshot_nominal_mean"]:.2f} to {outside["nominal_mean"]:.2f} '
                f'and randomized reward from {outside["snapshot_domain_randomized_mean"]:.2f} '
                f'to {outside["domain_randomized_mean"]:.2f}. These comparisons use separately '
                "trained policies for each observation layout.",
            ])
    lines.extend([
        "", "[Paired metrics](training_seed_transfer_summary.csv) · "
        "[Market intervals](training_seed_gap_summary.csv) · "
        "[Behavior by market](training_seed_behavior_summary.csv)", "",
    ])
    return "\n".join(lines)
