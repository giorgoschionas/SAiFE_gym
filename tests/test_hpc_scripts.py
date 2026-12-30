"""Exercise the launchers without submitting jobs or installing dependencies."""

import csv
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


HPC = Path(__file__).resolve().parents[1] / "hpc"
JOBS = (
    "sbatch_domain_randomization_lp_smoke.sh",
    "sbatch_train_domain_randomization_lp_agent_cpu.sh",
    "sbatch_domain_randomization_lp_seed_sweep_cpu.sh",
    "sbatch_aggregate_domain_randomized_seed_sweep.sh",
)
DEFAULT_RESULTS = "experiments/results/domain_randomized_ppo"


@pytest.fixture
def cluster(tmp_path):
    project = tmp_path / "checkout with spaces"
    (project / "experiments/domain_randomization_rl").mkdir(parents=True)
    (project / "experiments/domain_randomization_rl/train_domain_randomization_lp_agent.py").touch()
    (project / "requirements.txt").touch()
    shutil.copytree(HPC, project / "hpc", ignore=shutil.ignore_patterns(".env"))
    capture = tmp_path / "python_calls.jsonl"
    module_calls = tmp_path / "module_calls.txt"
    scratch = tmp_path / "temporary files"
    scratch.mkdir()

    fake_python = tmp_path / "python"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, shlex, shutil, sys\n"
        "keys = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', "
        "'NUMEXPR_NUM_THREADS', 'PYTHONUNBUFFERED', 'MPLCONFIGDIR')\n"
        "modules = pathlib.Path(os.environ['MODULE_CALLS'])\n"
        "record = {'args': sys.argv[1:], 'cwd': os.getcwd(), "
        "'env': {key: os.environ.get(key) for key in keys}, "
        "'modules': modules.read_text().splitlines() if modules.exists() else []}\n"
        "with open(os.environ['CAPTURE'], 'a') as output:\n"
        "    output.write(json.dumps(record) + '\\n')\n"
        "if sys.argv[1:3] == ['-m', 'venv']:\n"
        "    bindir = pathlib.Path(sys.argv[3]) / 'bin'\n"
        "    bindir.mkdir(parents=True)\n"
        "    (bindir / 'activate').write_text('export PATH=' "
        "+ shlex.quote(str(bindir)) + ':\"$PATH\"\\n')\n"
        "    shutil.copy2(__file__, bindir / 'python')\n"
    )
    fake_python.chmod(0o755)

    def make_venv(path):
        bindir = path / "bin"
        bindir.mkdir(parents=True)
        shutil.copy2(fake_python, bindir / "python")
        (bindir / "activate").write_text(
            f'export PATH={shlex.quote(str(bindir))}:"$PATH"\n'
        )

    make_venv(project / "venv")
    env = {
        "PATH": "/usr/bin:/bin",
        "CAPTURE": str(capture),
        "MODULE_CALLS": str(module_calls),
        "TMPDIR": str(scratch),
        "SLURM_SUBMIT_DIR": str(project),
        "SLURM_JOB_ID": "1234",
        "SLURM_ARRAY_JOB_ID": "1234",
        "SLURM_ARRAY_TASK_ID": "0",
        "SLURM_JOB_PARTITION": "test_partition",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_NTASKS": "16",
    }

    def run(script, overrides=None, *, cwd=None, staged=False):
        invocation_env = env | (overrides or {})
        invocation_env = {k: str(v) for k, v in invocation_env.items() if v is not None}
        source = project / "hpc" / script
        if staged:
            source = tmp_path / "scheduler_copy.sh"
            shutil.copy2(project / "hpc" / script, source)
        result = subprocess.run(
            ["/bin/bash", str(source)],
            cwd=cwd or tmp_path,
            env=invocation_env,
            text=True,
            capture_output=True,
            timeout=15,
        )
        calls = [json.loads(line) for line in capture.read_text().splitlines()] if capture.exists() else []
        return result, calls

    return project, scratch, make_venv, fake_python, run


def option(call, flag):
    return call["args"][call["args"].index(flag) + 1]


@pytest.fixture
def submit_transfer(cluster):
    project = cluster[0]
    directory = project.parent
    sbatch = directory / "sbatch"
    sbatch.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "path = pathlib.Path('logs/submitted.jsonl')\n"
        "job = 100 + (len(path.read_text().splitlines()) if path.exists() else 0)\n"
        "with path.open('a') as log:\n"
        "    print(json.dumps(dict(args=sys.argv[1:], env=dict(os.environ))), file=log)\n"
        "if job == 102 and 'FAIL' in os.environ: sys.exit(1)\n"
        "print(f'{job};cluster')\n"
    )
    sbatch.chmod(0o755)
    runner = project / "hpc/submit_domain_randomization_transfer.sh"

    def run(*args, **overrides):
        return subprocess.run(
            ["/bin/bash", str(runner), *args], cwd=directory, text=True,
            capture_output=True, timeout=15, env={
                "PATH": f"{directory}:/usr/bin:/bin", "SAIFE_PROJECT_DIR": str(project),
                "SAIFE_PYTHON_MODULE": "python/3.12", "SBATCH_PARTITION": "cpu",
                "SEED_START": "999", "OUTPUT_DIR": "stale", "TOTAL_TIMESTEPS": "1",
                "EVAL_STRESS_SIGMA_VALUES": "0", "SNAPSHOT_INPUT_DIR": "old_snapshot",
                "N_EVAL_EPISODES": "2", "EPISODE_OFFSET": "0", **overrides,
            },
        )

    return project / "logs", run


def test_transfer_preview_has_no_side_effects(submit_transfer):
    logs, run = submit_transfer
    preview = run()
    assert preview.returncode == 0
    assert "DR_PROFILE=transfer" in preview.stdout
    assert "afterok:PLAN_history:PLAN_snapshot" in preview.stdout
    assert "dr_budget" not in preview.stdout
    assert "dr_actions" not in preview.stdout
    assert "dr_actions" in run("--dry-run", "--with-action-control").stdout
    assert run("--dry-run").stdout == preview.stdout
    assert "dr_budget" in run("--dry-run", "--with-long-run").stdout
    assert run("--submit", "--dry-run").returncode == 2
    assert run("--submit", "--typo").returncode == 2
    assert not logs.exists()


def test_transfer_submissions_pair_the_right_jobs_and_paths(submit_transfer):
    logs, run = submit_transfer
    result = run("--submit", "--with-long-run")
    assert result.returncode == 0, result.stderr
    jobs = [json.loads(row) for row in (logs / "submitted.jsonl").read_text().splitlines()]
    with (logs / "transfer_100.tsv").open() as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    assert len(rows) == len(jobs) == 10
    assert [row["job_id"] for row in rows] == [str(i) for i in range(100, 110)]
    base = f"{DEFAULT_RESULTS}/transfer"
    history = f"{base}/market_history/seed_sweep/100"
    snapshot = f"{base}/snapshot/seed_sweep/102"
    for i, (row, job) in enumerate(zip(rows, jobs)):
        env, args = job["env"], job["args"]
        assert env["SBATCH_PARTITION"] == "cpu" and env["SAIFE_PYTHON_MODULE"] == "python/3.12"
        assert "N_EVAL_EPISODES" not in env and "EPISODE_OFFSET" not in env
        assert env.get("SEED_START") == ("143" if i == 5 else None)
        assert env.get("TOTAL_TIMESTEPS") == ("30000000" if i == 8 else None)
        assert env.get("EVAL_STRESS_SIGMA_VALUES") == ("0.0075 0.075" if i == 5 else None)
        assert "--parsable" in args and "--export=ALL" in args
        if i in (0, 2, 5, 8):
            assert args[-1] == "hpc/" + JOBS[2]
            assert "--array=0-9" in args and option(job, "-n") == "1"
            assert env["DR_PROFILE"] == "transfer" and "OUTPUT_DIR" not in env
            mode = "snapshot" if i == 2 else "market_history"
            assert env["OBSERVATION_MODE"] == mode
            assert row["result_directory"] == f"{base}/{mode}/seed_sweep/{100 + i}"
        else:
            dep = {1: "100", 3: "102", 4: "100:102", 6: "105", 7: "100", 9: "108"}[i]
            assert f"--dependency=afterok:{dep}" in args
            if i == 7:
                assert args[-1] == "hpc/sbatch_replay_domain_randomized_seed_sweep.sh"
                assert env["INPUT_DIR"] == history and "OUTPUT_DIR" not in env
                assert row["result_directory"] == f"{history}/replay/107"
            else:
                assert args[-1] == "hpc/" + JOBS[3]
                if i == 4:
                    assert env["INPUT_DIR"] == history and env["SNAPSHOT_INPUT_DIR"] == snapshot
                    assert row["result_directory"] == env["OUTPUT_DIR"] == f"{history}/with_snapshot_control"
                else:
                    assert "SNAPSHOT_INPUT_DIR" not in env and "OUTPUT_DIR" not in env
                    assert env["INPUT_DIR"] == rows[i - 1]["result_directory"]
                    assert row["result_directory"] == env["INPUT_DIR"] + "/aggregate"
    assert jobs[5]["env"]["EVALUATION_SEED"] == "4000042"
    assert jobs[5]["env"]["EVAL_STRESS_ARRIVAL_RATE_VALUES"] == "125 475"


@pytest.mark.parametrize("extra", [(), ("--with-long-run",)])
def test_transfer_action_control_keeps_primary_settings_and_own_summary(submit_transfer, extra):
    logs, run = submit_transfer
    result = run("--submit", "--with-action-control", *extra, TAU="7", TICK_STRIDE="1")
    assert result.returncode == 0, result.stderr
    jobs = [json.loads(row) for row in (logs / "submitted.jsonl").read_text().splitlines()]
    with (logs / "transfer_100.tsv").open() as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    assert len(rows) == len(jobs) == (12 if extra else 10)
    control, summary = jobs[-2:]
    assert rows[-2]["stage"] == "actions" and rows[-1]["stage"] == "actions_summary"
    job_id = rows[-2]["job_id"]
    directory = f"{DEFAULT_RESULTS}/transfer/market_history/seed_sweep/{job_id}"
    assert rows[-2]["result_directory"] == directory
    assert rows[-1]["result_directory"] == directory + "/aggregate"
    assert option(control, "-J") == "dr_actions"
    assert control["args"] == ["dr_actions" if x == "dr_history" else x for x in jobs[0]["args"]]
    assert control["env"] == {**jobs[0]["env"], "TAU": "50", "TICK_STRIDE": "5"}
    for job in [*jobs[:-2], summary]:
        assert "TAU" not in job["env"] and "TICK_STRIDE" not in job["env"]
    assert summary["args"][-1] == "hpc/" + JOBS[3]
    assert f"--dependency=afterok:{job_id}" in summary["args"]
    assert summary["env"]["INPUT_DIR"] == directory
    assert "OUTPUT_DIR" not in summary["env"] and "SNAPSHOT_INPUT_DIR" not in summary["env"]


def test_transfer_failure_keeps_successful_job_ids(submit_transfer):
    logs, run = submit_transfer
    result = run("--submit", FAIL="yes")
    assert result.returncode != 0 and "failed for snapshot" in result.stderr
    with (logs / "transfer_100.tsv").open() as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    assert [row["stage"] for row in rows] == ["history", "history_summary"]
    assert len((logs / "submitted.jsonl").read_text().splitlines()) == 3


@pytest.mark.parametrize("script", JOBS)
@pytest.mark.parametrize("location", ["submission", "explicit", "working_directory"])
def test_jobs_find_checkout_and_environment_without_modules(cluster, script, location):
    project, scratch, make_venv, _, run = cluster
    overrides = {}
    if location == "explicit":
        custom_venv = project.parent / "external environment"
        make_venv(custom_venv)
        overrides = {
            "SAIFE_PROJECT_DIR": project,
            "SAIFE_VENV_DIR": custom_venv,
            "SLURM_SUBMIT_DIR": project.parent / "not the checkout",
        }
    elif location == "working_directory":
        overrides = {"SLURM_SUBMIT_DIR": None, "SAIFE_VENV_DIR": "venv"}

    result, calls = run(script, overrides, cwd=project, staged=True)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1
    call = calls[0]
    assert call["cwd"] == str(project)
    assert call["modules"] == []
    assert call["env"]["OMP_NUM_THREADS"] == "16"
    assert call["env"]["MKL_NUM_THREADS"] == "16"
    assert call["env"]["OPENBLAS_NUM_THREADS"] == "16"
    assert call["env"]["NUMEXPR_NUM_THREADS"] == "16"
    assert call["env"]["PYTHONUNBUFFERED"] == "1"
    if "aggregate" in script:
        assert call["args"][:2] == ["-u", "experiments/domain_randomization_rl/aggregate_domain_randomized_seed_sweep.py"]
        assert option(call, "--input-dir") == f"{DEFAULT_RESULTS}/seed_sweep"
        assert option(call, "--output-dir") == f"{DEFAULT_RESULTS}/seed_sweep/aggregate"
    else:
        assert call["args"][:2] == ["-u", "experiments/domain_randomization_rl/train_domain_randomization_lp_agent.py"]
        assert option(call, "--background-liquidity") == "30000.0"
        cache = Path(call["env"]["MPLCONFIGDIR"])
        assert cache.parent == scratch
        assert cache.is_dir()
        if "smoke" in script:
            assert "--smoke-test" in call["args"]
            assert option(call, "--output-dir") == f"{DEFAULT_RESULTS}/smoke"
        else:
            suffix = "seed_sweep/seed_43" if "seed_sweep" in script else "full"
            assert option(call, "--output-dir") == f"{DEFAULT_RESULTS}/{suffix}"
            assert option(call, "--seed") == ("43" if "seed_sweep" in script else "42")
            assert option(call, "--total-timesteps") == "10000000"


@pytest.mark.parametrize("script", (*JOBS, "setup_env.sh"))
def test_explicit_module_is_loaded_before_python(cluster, script):
    _, _, _, _, run = cluster
    result, calls = run(script, {
        "SAIFE_PYTHON_MODULE": "python/example",
        "BASH_FUNC_module%%": '() { printf "%s\\n" "$*" >> "$MODULE_CALLS"; }',
    })
    assert result.returncode == 0, result.stderr
    assert calls
    assert all(call["modules"] == ["purge", "load python/example"] for call in calls)


@pytest.mark.parametrize("script", (*JOBS, "setup_env.sh"))
@pytest.mark.parametrize("failure", ["checkout", "environment", "module_unavailable", "module_load"])
def test_missing_prerequisites_stop_before_python(cluster, script, failure):
    project, _, _, _, run = cluster
    if failure == "checkout":
        overrides = {"SAIFE_PROJECT_DIR": project / "missing"}
        expected = "SAIFE_PROJECT_DIR"
    elif failure == "environment":
        invalid_venv = project / "invalid environment"
        invalid_venv.mkdir()
        overrides = {"SAIFE_VENV_DIR": invalid_venv}
        expected = "SAIFE_VENV_DIR"
    elif failure == "module_unavailable":
        overrides = {"SAIFE_PYTHON_MODULE": "python/example"}
        expected = "'module' is unavailable"
    else:
        overrides = {
            "SAIFE_PYTHON_MODULE": "python/example",
            "BASH_FUNC_module%%": '() { if [ "$1" = load ]; then echo "Module load failed" >&2; return 1; fi; }',
        }
        expected = "Module load failed"
    result, calls = run(script, overrides)
    assert result.returncode != 0
    assert expected in result.stderr
    assert not calls


@pytest.mark.parametrize("task_id, seed", [(0, 43), (4, 47), (9, 52)])
def test_sweep_preserves_seed_mapping_and_submission_overrides(cluster, task_id, seed):
    project, _, _, _, run = cluster
    cache = project / "custom cache"
    result, calls = run(JOBS[2], {
        "SLURM_ARRAY_TASK_ID": task_id,
        "OUTPUT_DIR": "results with spaces",
        "MPLCONFIGDIR": cache,
        "TOTAL_TIMESTEPS": "200",
        "NUM_TRAJECTORIES": "2",
        "EVALUATION_SEED": "2468",
        "EVAL_STRESS_SIGMA_VALUES": "0.06 0.09",
    })
    assert result.returncode == 0, result.stderr
    call = calls[0]
    assert option(call, "--seed") == str(seed)
    assert option(call, "--output-dir") == f"results with spaces/seed_{seed}"
    assert option(call, "--total-timesteps") == "200"
    assert option(call, "--num-trajectories") == "2"
    assert option(call, "--train-domains-per-reset") == "2"
    assert option(call, "--evaluation-seed") == "2468"
    start = call["args"].index("--eval-stress-sigma-values") + 1
    assert call["args"][start:start + 2] == ["0.06", "0.09"]
    assert call["env"]["MPLCONFIGDIR"] == str(cache)
    assert cache.is_dir()


def test_replication_uses_new_seed_block_and_same_transfer_defaults(cluster):
    *_, run = cluster
    result, calls = run(JOBS[2], {
        "DR_PROFILE": "transfer", "SEED_START": "143", "SLURM_ARRAY_TASK_ID": "9",
        "EVALUATION_SEED": "4000042",
    })
    assert result.returncode == 0, result.stderr
    assert option(calls[0], "--seed") == "152"
    assert option(calls[0], "--evaluation-seed") == "4000042"
    assert option(calls[0], "--output-dir").endswith("/seed_sweep/1234/seed_152")


def test_replay_requires_complete_pairs_and_uses_allocated_workers(cluster):
    project, _, _, _, run = cluster
    script = "sbatch_replay_domain_randomized_seed_sweep.sh"
    (project / "experiments/domain_randomization_rl/evaluate_domain_randomization_lp_agents.py").touch()
    options = {"INPUT_DIR": "matched pairs", "SLURM_CPUS_PER_TASK": 3}
    for seed in [43, 44]:
        directory = project / "matched pairs" / f"seed_{seed}" / "run_001"
        directory.mkdir(parents=True)
        result, calls = run(script, options, staged=True)
        assert result.returncode != 0 and not calls
        (directory / "evaluation_grid.csv").write_text("completed")
    result, calls = run(script, options, staged=True)
    assert result.returncode == 0, result.stderr
    command, = calls
    assert option(command, "--workers") == "3"
    assert command["env"]["OMP_NUM_THREADS"] == "1"
    assert option(command, "--episode-offset") == "20"
    assert option(command, "--output-dir") == "matched pairs/replay/1234"
    for arg in ("--saved-grid", "--decompose-history", "matched pairs/seed_43/run_001",
                "matched pairs/seed_44/run_001", "nominal_ppo", "domain_randomized_ppo"):
        assert arg in command["args"]


@pytest.mark.parametrize("start", ["-1", "1.5", "1+2", "4294967295", "99999999999999999999"])
def test_invalid_replication_seed_does_not_launch_python(cluster, start):
    *_, run = cluster
    result, calls = run(JOBS[2], {"SLURM_ARRAY_TASK_ID": "1", "SEED_START": start})
    assert result.returncode != 0 and "SEED_START" in result.stderr
    assert not calls


def test_smoke_output_and_existing_aggregation_input_can_be_overridden(cluster):
    _, _, _, _, run = cluster
    result, calls = run(JOBS[0], {"OUTPUT_DIR": "custom smoke"})
    assert result.returncode == 0, result.stderr
    assert option(calls[-1], "--output-dir") == "custom smoke"
    result, calls = run(JOBS[3], {"INPUT_DIR": "previous sweep"})
    assert result.returncode == 0, result.stderr
    assert option(calls[-1], "--input-dir") == "previous sweep"
    assert option(calls[-1], "--output-dir") == "previous sweep/aggregate"
    result, calls = run(JOBS[3], {"INPUT_DIR": "history", "SNAPSHOT_INPUT_DIR": "snapshot control"})
    assert result.returncode == 0, result.stderr
    assert option(calls[-1], "--snapshot-input-dir") == "snapshot control"


@pytest.mark.parametrize("script", JOBS[:3])
def test_background_liquidity_override_reaches_training(cluster, script):
    _, _, _, _, run = cluster
    result, calls = run(script, {"BACKGROUND_LIQUIDITY": "45000"})
    assert result.returncode == 0, result.stderr
    assert option(calls[-1], "--background-liquidity") == "45000"


@pytest.mark.parametrize("script", JOBS[:3])
@pytest.mark.parametrize("observation_mode", ["market_history", "snapshot"])
def test_transfer_profile_reaches_real_parser_without_starting_ppo(cluster, script, observation_mode):
    from experiments.domain_randomization_rl import train_domain_randomization_lp_agent as training

    *_, run = cluster
    result, calls = run(script, {"DR_PROFILE": "transfer", "OBSERVATION_MODE": observation_mode}, staged=True)
    assert result.returncode == 0, result.stderr
    args = training.parse_args(calls[-1]["args"][2:])
    training.apply_smoke_overrides(args)
    training.validate_and_derive_decision_timing(args)
    training.resolve_train_domains_per_reset(args)
    training.validate_evaluation_configuration(args)
    assert args.observation_mode == observation_mode
    assert args.seed_protocol == "paired"
    assert args.domain_sampling == "stratified"
    assert args.train_domains_per_reset == args.num_trajectories
    assert args.tau == 150 and args.tick_stride == 25
    assert args.nominal_sigma == .04 and args.nominal_arrival_rate == 300
    assert (args.nominal_sigma, args.nominal_arrival_rate) in {
        (r.parameters.sigma, r.parameters.arrival_rate) for r in training.evaluation_regimes(args)
    }
    assert args.max_agent_decisions_per_episode == (2 if args.smoke_test else 10)
    assert len(training.evaluation_regimes(args)) == (4 if args.smoke_test else 25)
    root = f"{DEFAULT_RESULTS}/transfer/{observation_mode}"
    assert args.output_dir.startswith(root)
    if "seed_sweep" in script:
        assert args.output_dir == f"{root}/seed_sweep/1234/seed_43"


def test_transfer_launcher_preserves_partial_range_and_action_overrides(cluster):
    *_, run = cluster
    result, calls = run(JOBS[2], {
        "DR_PROFILE": "transfer", "TRAIN_SIGMA_MIN": ".008", "TRAIN_ARRIVAL_RATE_MAX": "475",
        "DOMAIN_SAMPLING": "iid", "SEED_PROTOCOL": "legacy", "TICK_STRIDE": "10", "TAU": "120",
    })
    assert result.returncode == 0, result.stderr
    args = calls[-1]["args"]
    for key, values in (
        ("--train-sigma-range", [".008", "0.07"]),
        ("--train-arrival-rate-range", ["150", "475"]),
        ("--domain-sampling", ["iid"]), ("--seed-protocol", ["legacy"]),
        ("--tick-stride", ["10"]), ("--tau", ["120"]),
    ):
        index = args.index(key) + 1
        assert args[index:index + len(values)] == values


def test_setup_creates_environment_using_its_checkout_from_another_directory(cluster):
    project, _, _, fake_python, run = cluster
    fake_python.with_name("python3").symlink_to(fake_python)
    result, calls = run("setup_env.sh", {
        "PATH": f"{fake_python.parent}:/usr/bin:/bin",
        "SAIFE_VENV_DIR": "new environment",
        "SLURM_SUBMIT_DIR": project.parent / "unrelated submission directory",
    })
    assert result.returncode == 0, result.stderr
    assert calls[0]["args"] == ["-m", "venv", str(project / "new environment")]
    assert calls[1]["args"] == ["-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"]
    assert calls[2]["args"] == ["-m", "pip", "install", "-r", "requirements.txt"]
    assert calls[3]["args"] == ["-"]
    assert all(call["cwd"] == str(project) for call in calls)
    assert (project / "logs").is_dir()
    assert (project / DEFAULT_RESULTS).is_dir()


@pytest.mark.parametrize(("script", "driver"), [
    ("sbatch_fine_volatility_sweep.sh", "volatility"),
    ("sbatch_background_liquidity_sweep.sh", "background-liquidity"),
])
def test_periodic_job_uses_allocated_processes_and_shared_output(cluster, script, driver):
    project, _, _, _, run = cluster
    runner = "experiments/wider-positions-drivers/fine_volatility_sweep.py"
    (project / runner).parent.mkdir()
    (project / runner).touch()
    profile = project / "shell_profile"
    profile.write_text('unset BASH_ENV\nmodule() { echo "$*" >> "$MODULE_CALLS"; }\n')
    result, calls = run(script, {
        "BASH_ENV": profile, "SAIFE_PYTHON_MODULE": "python/example",
        "SLURM_CPUS_PER_TASK": "8", "OUTPUT_DIR": "output with spaces",
    }, staged=True)
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1 and calls[0]["cwd"] == str(project)
    assert calls[0]["modules"] == ["purge", "load python/example"]
    assert calls[0]["args"] == ["-u", runner, "--driver", driver, "--workers", "8", "--output-dir", "output with spaces"]
    assert calls[0]["env"]["OPENBLAS_NUM_THREADS"] == calls[0]["env"]["OMP_NUM_THREADS"] == "1"
