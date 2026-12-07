"""Submit training runs as Slurm jobs and check on them.

Written for the Duke CS cluster (partition compsci-gpu). Each call to submit()
sends one job array, and each task of the array is one run on its own GPU, so
runs survive a closed laptop and never share a card. Both functions are meant
to be called from a notebook.

    scancel <array job id>      stops every run of one submit() call
"""

import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent

PARTITION = "compsci-gpu"
GPU_TYPE = "rtx_2080"       # one GPU type for every run, so all results come from the same hardware
CPUS = 2
MEMORY = "8G"
TIME_LIMIT = "1:00:00"      # a 40k-epoch run takes about 7 minutes
MAX_AT_ONCE = 16            # runs of one array that may hold a GPU at the same time


def my_jobs(experiment):
    """This experiment's queued and running runs as {run name: state}, e.g. {"seed0": "RUNNING"}."""
    log_dir = REPO / experiment / "logs"
    # -r gives one line per array task: the array's job name, the task's index, its state.
    squeue = subprocess.run(["squeue", "--me", "-r", "--noheader", "--format=%j %K %T"], capture_output=True, text=True)
    jobs = {}
    for line in squeue.stdout.splitlines():
        job_name, index, state = line.split()
        list_file = log_dir / f"{job_name}.txt"
        if list_file.exists():                      # one of our arrays; task i is the run on line i
            jobs[list_file.read_text().split()[int(index)]] = state
    return jobs


def submit(experiment, run_names, script="train.py"):
    """Submit the runs as one job array. Each task runs `python <experiment>/<script> <run_name>`.

    Runs that are already finished, queued or running are skipped, so calling
    this twice (or "Run All" in a notebook) never starts a duplicate.
    """
    log_dir = REPO / experiment / "logs"
    log_dir.mkdir(exist_ok=True)
    jobs = my_jobs(experiment)

    new_runs = []
    for run_name in run_names:
        finished = (REPO / experiment / "runs" / run_name / "summary.json").exists()
        if not finished and run_name not in jobs:
            new_runs.append(run_name)
    if len(new_runs) < len(run_names):
        print(f"{len(run_names) - len(new_runs)} of {len(run_names)} runs are already finished, queued or running: skipped")
    if not new_runs:
        return

    # The array is named after the file that lists its runs: task i runs line i + 1.
    # The name holds the time to the second, so wait one: two launches in a row never share a name.
    time.sleep(1)
    job_name = f"{experiment}-{time.strftime('%m%d-%H%M%S')}"
    list_file = log_dir / f"{job_name}.txt"
    list_file.write_text("\n".join(new_runs) + "\n")

    # The job uses the same Python that is running this code, so it gets
    # the same environment without having to activate conda.
    command = (
        f'run=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {list_file}); '
        f"exec {sys.executable} -u {experiment}/{script} $run > {log_dir}/$run-$SLURM_ARRAY_JOB_ID.out 2>&1"
    )
    sbatch = subprocess.run(
        [
            "sbatch",
            f"--job-name={job_name}",
            f"--array=0-{len(new_runs) - 1}%{MAX_AT_ONCE}",
            f"--partition={PARTITION}",
            f"--gres=gpu:{GPU_TYPE}:1",
            f"--cpus-per-task={CPUS}",
            f"--mem={MEMORY}",
            f"--time={TIME_LIMIT}",
            "--output=/dev/null",                   # each task writes its own log file, see `command`
            f"--wrap={command}",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    print(f"{len(new_runs)} runs: {sbatch.stdout.strip()}{sbatch.stderr.strip()}")


def run_state(run_dir, job_state):
    """PENDING or RUNNING while Slurm has the job; afterwards, what the run folder shows."""
    if job_state:
        return job_state
    if (run_dir / "summary.json").exists():
        return "DONE"
    if run_dir.exists():
        return "STOPPED"        # has output but no job and no summary: it died, see logs/
    return "NOT STARTED"


def status(experiment, run_names):
    """A table with one row per run: state, last epoch saved, latest accuracies, speed."""
    jobs = my_jobs(experiment)
    rows = []
    for run_name in run_names:
        run_dir = REPO / experiment / "runs" / run_name
        row = {"run": run_name, "state": run_state(run_dir, jobs.get(run_name))}

        metrics_file = run_dir / "metrics.csv"
        if metrics_file.exists():
            metrics = pd.read_csv(metrics_file)
            latest = metrics.iloc[-1]
            row["epoch"] = int(latest.epoch)
            row["train_acc"] = round(latest.train_acc, 3)
            row["test_acc"] = round(latest.test_acc, 3)

            # config.json is written when the run starts and metrics.csv at every save,
            # so the time between them is how long those epochs took. A run continued
            # from a checkpoint has trained one epoch per row after its first, not `epoch` epochs.
            seconds = metrics_file.stat().st_mtime - (run_dir / "config.json").stat().st_mtime
            row["epochs_per_sec"] = round((len(metrics) - 1) / max(seconds, 1))
        rows.append(row)

    table = pd.DataFrame(rows).set_index("run")
    for column in ["epoch", "epochs_per_sec"]:
        if column in table:
            table[column] = table[column].astype("Int64")   # whole numbers, blank for runs with no metrics yet
    return table
