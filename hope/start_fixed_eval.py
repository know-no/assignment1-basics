"""Start the CPU evaluator beside an existing TinyPretrain worker without changing the trainer."""

import argparse
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer-pid", type=int, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    proc = Path("/proc") / str(args.trainer_pid)
    argv = os.fsdecode((proc / "cmdline").read_bytes()).strip("\0").split("\0")
    if "-m" not in argv or argv[argv.index("-m") + 1] != "cs336_basics.train":
        parser.error("PID is not the pretraining entry point")
    env = dict(item.split("=", 1) for item in os.fsdecode((proc / "environ").read_bytes()).split("\0") if item)
    if env.get("AFO_APPID") != args.job_id:
        parser.error("Trainer belongs to a different Hope job")
    cwd = (proc / "cwd").resolve()
    run_dir = (cwd / argv[argv.index("--checkpoint-path") + 1]).parent
    output = run_dir / "fixed_eval"
    output.mkdir(exist_ok=True)
    env.update(CUDA_VISIBLE_DEVICES="", HOPE_TRACKING_RANK="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", PYTHONPATH=os.pathsep.join((str(cwd), env.get("PYTHONPATH", ""))))
    evaluator = Path(__file__).resolve().with_name("fixed_eval.py")
    command = ["nice", "-n", "15", str((proc / "exe").resolve()), "-u", str(evaluator),
               "--run-dir", str(run_dir), "--train-data", argv[argv.index("--train-data") + 1],
               "--val-data", argv[argv.index("--val-data") + 1], "--baseline", args.baseline]
    with (output / "evaluator.log").open("a") as log:
        child = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
    print(f"CPU evaluator PID {child.pid}, training PID {args.trainer_pid}, log {log.name}")


if __name__ == "__main__":
    main()
