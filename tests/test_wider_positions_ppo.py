"""Check that the sweep trains and compares the archived LP decision problems."""

import argparse
import csv
from importlib import import_module
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

sweep = import_module("experiments.wider-positions-drivers.ppo_sweep")
experiment = import_module("experiments.wider-positions-drivers.ppo_experiment")


def test_archived_training_grid_and_objectives():
    cells = sweep.plan("all", False)
    assert len(cells) == len({sweep.cell_path(Path(), c) for c in cells}) == 39
    for cell in cells:
        assert cell["periodic_rebalance_every"] == cell["decision_stride"] == 100
        assert 1 <= cell["reference_width"] <= cell["tau"]
        assert cell["validation_seed"] + cell["convergence_n_eval_episodes"] + 4 < cell["evaluation_seed"]
    liquidity = [c for c in cells if c["suite"] == "liquidity-ppo"]
    assert {c["background_liquidity"] for c in liquidity} == {10000, 15000, 20000, 25000, 30000}
    assert all(c["half_widths"] is None and c["inventory_phi"] == 0.4 for c in liquidity)
    volatility = [c for c in cells if c["suite"] == "volatility-ppo"]
    assert {c["seed"] for c in volatility} == {43, 44, 45}
    assert all(c["half_widths"][0] == 2 and c["inventory_phi"] == 0 for c in volatility)
    cara = [c for c in cells if c["suite"] == "cara"]
    assert len(cara) == 9 and max(c["risk_aversion"] for c in cara) == 0.1
    assert all(c["half_widths"][-1] == c["tau"] == 250 for c in cara)


@pytest.mark.parametrize("suite", ["liquidity-ppo", "volatility-ppo", "cara"])
def test_constant_ppo_decision_reproduces_periodic_paths_and_reward(suite):
    args = argparse.Namespace(**sweep.plan(suite, True)[0])
    width = args.periodic_width

    class FixedPolicy:
        def predict(self, obs, deterministic):
            assert deterministic
            if args.half_widths is None:
                # Structured action indices for center zero, full half-width, rebalance.
                return np.tile([args.tau // args.tick_stride, width // args.tick_stride - 1, 0],
                               (len(obs), 1)), None
            return np.full(len(obs), args.half_widths.index(width)), None

    learned = experiment.rollout(args, args.evaluation_seed, 2, model=FixedPolicy())
    periodic = experiment.rollout(args, args.evaluation_seed, 2, width=width)
    np.testing.assert_array_equal(learned[0], periodic[0])
    np.testing.assert_array_equal(learned[1], periodic[1])
    assert learned[2] == periodic[2]
    pnl, reward, diagnostics = learned
    assert diagnostics["mean_active_range_width_ticks"] == 2 * width
    assert diagnostics["mean_rebalances_after_deployment_per_path"] == 1
    if args.risk_aversion is not None:
        risk = args.risk_aversion
        np.testing.assert_allclose(reward, -np.expm1(-risk * pnl) / risk)
        assert experiment.certainty_equivalent(pnl, risk) == pytest.approx(-np.log1p(-risk * reward.mean()) / risk)
    elif args.inventory_phi:
        assert reward.mean() < pnl.mean()
    else:
        np.testing.assert_allclose(reward, pnl)


def test_overlapping_stage_publication_keeps_completed_result(tmp_path):
    destination = tmp_path / "evaluation"
    for worker in ("first", "second"):
        pending = tmp_path / worker
        pending.mkdir()
        (pending / "comparison.csv").write_text(worker)
        experiment.publish_stage(pending, destination)
    assert (destination / "comparison.csv").read_text() == "first"


def test_evaluation_batches_have_disjoint_component_seeds():
    seeds = list(experiment.episode_seeds(300042, 50))
    assert len(seeds) == 50 and seeds[0] == 300042
    assert len({seed + offset for seed in seeds for offset in range(5)}) == 50 * 5


@pytest.mark.parametrize("staged", [False, True])
def test_slurm_dependency_chain_and_array_indices(tmp_path, staged):
    root = sweep.HERE.parents[1]
    capture = tmp_path / "calls"
    sbatch = tmp_path / "sbatch"
    sbatch.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\t" "$@" >> "$CAPTURE"\n'
        'echo >> "$CAPTURE"\n'
        'echo "$(wc -l < "$CAPTURE");cluster"\n'
    )
    sbatch.chmod(0o755)
    # Run the real planner through the batch launcher, with a minimal venv.
    bindir = tmp_path / "venv/bin"
    bindir.mkdir(parents=True)
    (bindir / "python").symlink_to(sys.executable)
    (bindir / "activate").write_text('export PATH="$SAIFE_VENV_DIR/bin:$PATH"\n')
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    for name in ("experiments", "hpc"):
        (checkout / name).symlink_to(root / name, target_is_directory=True)
    env = {**os.environ, "SAIFE_PROJECT_DIR": str(checkout), "SAIFE_VENV_DIR": str(bindir.parent),
           "SAIFE_PYTHON_MODULE": "", "MAX_CONCURRENT": "2", "CAPTURE": str(capture),
           "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    script = checkout / "hpc/submit_wider_positions_ppo.sh"
    if staged:
        # sbatch executes a spool copy. Only the submission directory points
        # back to the checkout when there is no explicit project override.
        script = shutil.copy2(script, tmp_path / "slurm_script")
        del env["SAIFE_PROJECT_DIR"]
        env["SLURM_SUBMIT_DIR"] = str(checkout)
    output = tmp_path / "results with spaces"
    subprocess.run(["bash", script, "--suite", "volatility-ppo",
                    "--output-dir", output], cwd=tmp_path, env=env, check=True)
    with capture.open(newline="") as stream:
        train, evaluate, summary = csv.reader(stream, delimiter="\t")
    assert "--array=0-14%2" in train and "--array=0-14%2" in evaluate
    assert "--dependency=aftercorr:1" in evaluate and "--dependency=afterok:2" in summary
    for call, stage in zip((train, evaluate, summary), ("train", "evaluate", "summarize")):
        assert call[call.index(stage) + 1:-1] == ["--suite", "volatility-ppo", "--output-dir", str(output)]
