"""CLI for validating and planning the experiment matrix."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from .config import discover_experiments, load_experiment
from .evaluation import score_response
from .planner import build_plan
from .runtime import execute_experiment, execute_matrix


def _variation_root() -> Path:
    return Path(__file__).resolve().parents[2] / "variations"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _venv_python() -> Path:
    return _project_root() / ".venv" / "bin" / "python"


def _query_gpu_memory_used() -> int | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
            env=_clean_env(),
        )
    except FileNotFoundError:
        return None
    if proc.returncode != 0:
        return None
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        return int(lines[0])
    except ValueError:
        return None


def _wait_for_gpu(max_used_mib: int, poll_seconds: int, timeout_seconds: int) -> dict[str, int | bool]:
    started = time.time()
    while True:
        used = _query_gpu_memory_used()
        if used is None:
            return {"gpu_detected": False, "used_mib": -1, "timed_out": False}
        if used <= max_used_mib:
            return {"gpu_detected": True, "used_mib": used, "timed_out": False}
        if timeout_seconds > 0 and time.time() - started >= timeout_seconds:
            return {"gpu_detected": True, "used_mib": used, "timed_out": True}
        time.sleep(poll_seconds)


def _cmd_validate() -> int:
    experiments = discover_experiments(_variation_root())
    payload = {
        "validated": len(experiments),
        "variations": [experiment.name for experiment in experiments],
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_matrix() -> int:
    experiments = discover_experiments(_variation_root())
    payload = []
    for experiment in experiments:
        payload.append(
            {
                "variation": experiment.name,
                "base_model": experiment.base_model,
                "phases": [phase.objective for phase in experiment.phases],
                "runtime": [phase.runtime for phase in experiment.phases],
                "inference": experiment.inference.strategy,
                "benchmarks": [benchmark.name for benchmark in experiment.evaluation.benchmark_refs],
            }
        )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_plan(variation: str | None, plan_all: bool) -> int:
    experiments = discover_experiments(_variation_root())
    if plan_all:
        plans = [build_plan(experiment).to_dict() for experiment in experiments]
        print(json.dumps(plans, indent=2))
        return 0
    if not variation:
        raise SystemExit("--variation is required unless --all is set")
    experiment = next((item for item in experiments if item.name == variation), None)
    if experiment is None:
        raise SystemExit(f"Unknown variation: {variation}")
    print(json.dumps(build_plan(experiment).to_dict(), indent=2))
    return 0


def _cmd_score(gold: str, response: str, require_think: bool, require_code: bool) -> int:
    score = score_response(response=response, gold_answer=gold, require_think=require_think, require_code=require_code)
    print(json.dumps(score.__dict__, indent=2))
    return 0


def _cmd_run(variation: str | None, run_all: bool, phase: str | None, output_root: str | None) -> int:
    experiments = discover_experiments(_variation_root())
    if run_all:
        results = execute_matrix(experiments, output_root=output_root)
        payload = {
            "executed": len(results),
            "variations": [result.variation for result in results],
            "leaderboard_path": results[0].leaderboard_path if results else None,
            "output_root": output_root or str((_project_root() / "results" / "runs").relative_to(_project_root())),
        }
        print(json.dumps(payload, indent=2))
        return 0
    if not variation:
        raise SystemExit("--variation is required unless --all is set")
    experiment = next((item for item in experiments if item.name == variation), None)
    if experiment is None:
        raise SystemExit(f"Unknown variation: {variation}")
    print(json.dumps(execute_experiment(experiment, output_root=output_root, phase_name=phase).to_dict(), indent=2))
    return 0


def _cmd_smoke(wait_for_gpu: bool, gpu_max_used_mib: int, gpu_timeout_seconds: int, poll_seconds: int) -> int:
    project_root = _project_root()
    variation_root = _variation_root()
    results_dir = project_root / "results" / "smoke"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, object]] = []
    python_exe = _venv_python()
    env = _clean_env()

    for experiment in discover_experiments(variation_root):
        if wait_for_gpu:
            gpu_state = _wait_for_gpu(gpu_max_used_mib, poll_seconds, gpu_timeout_seconds)
            if gpu_state["timed_out"]:
                payload = {
                    "variation": experiment.name,
                    "target": "gpu_wait",
                    "returncode": 124,
                    "log": "",
                    "notes": f"Timed out waiting for GPU memory to fall below {gpu_max_used_mib} MiB; current usage {gpu_state['used_mib']} MiB.",
                }
                summary.append(payload)
                continue

        if not experiment.phases:
            command = [str(python_exe), "-m", "math_autoresearch.cli", "plan", "--variation", experiment.name]
            proc = subprocess.run(
                command,
                cwd=project_root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            log_path = results_dir / f"{experiment.name}.log"
            log_path.write_text(proc.stdout, encoding="utf-8")
            summary.append(
                {
                    "variation": experiment.name,
                    "target": "plan-only",
                    "returncode": proc.returncode,
                    "log": str(log_path.relative_to(project_root)),
                    "notes": "inference-only variation",
                }
            )
            continue

        for phase in experiment.phases:
            command = [
                str(python_exe),
                "-m",
                "math_autoresearch.train",
                "--config",
                str(experiment.config_path.relative_to(project_root)),
                "--phase",
                phase.name,
                "--dry-run",
            ]
            proc = subprocess.run(
                command,
                cwd=project_root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            log_path = results_dir / f"{experiment.name}__{phase.name}.log"
            log_path.write_text(proc.stdout, encoding="utf-8")
            summary.append(
                {
                    "variation": experiment.name,
                    "target": phase.name,
                    "returncode": proc.returncode,
                    "log": str(log_path.relative_to(project_root)),
                    "notes": phase.runtime,
                }
            )

    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    failures = [entry for entry in summary if entry["returncode"] != 0]
    print(
        json.dumps(
            {
                "total": len(summary),
                "failures": len(failures),
                "failures_detail": failures,
                "summary_path": str(summary_path.relative_to(project_root)),
            },
            indent=2,
        )
    )
    return 0 if not failures else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Math autoresearch CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("validate", help="Validate all experiment configs")
    subparsers.add_parser("matrix", help="Print the experiment matrix")

    plan_parser = subparsers.add_parser("plan", help="Print a variation plan")
    plan_parser.add_argument("--variation", help="Variation folder name")
    plan_parser.add_argument("--all", action="store_true", help="Print plans for all variations")

    score_parser = subparsers.add_parser("score", help="Score a single prediction against a gold answer")
    score_parser.add_argument("--gold", required=True)
    score_parser.add_argument("--response", required=True)
    score_parser.add_argument("--require-think", action="store_true")
    score_parser.add_argument("--require-code", action="store_true")

    run_parser = subparsers.add_parser("run", help="Execute a variation end to end with local scaffold artifacts")
    run_parser.add_argument("--variation", help="Variation folder name")
    run_parser.add_argument("--all", action="store_true", help="Execute all variations")
    run_parser.add_argument("--phase", help="Optional single phase to execute")
    run_parser.add_argument("--output-root", help="Optional output directory for run artifacts")

    smoke_parser = subparsers.add_parser("smoke", help="Run every variation through its current dry-run path")
    smoke_parser.add_argument("--wait-for-gpu", action="store_true", help="Wait for GPU memory pressure to drop before each run")
    smoke_parser.add_argument("--gpu-max-used-mib", type=int, default=512, help="Maximum used GPU memory to consider the device free")
    smoke_parser.add_argument("--gpu-timeout-seconds", type=int, default=0, help="Timeout while waiting for the GPU; 0 means wait forever")
    smoke_parser.add_argument("--poll-seconds", type=int, default=15, help="Polling interval while waiting for the GPU")

    args = parser.parse_args(argv)
    if args.command == "validate":
        return _cmd_validate()
    if args.command == "matrix":
        return _cmd_matrix()
    if args.command == "plan":
        return _cmd_plan(args.variation, args.all)
    if args.command == "score":
        return _cmd_score(args.gold, args.response, args.require_think, args.require_code)
    if args.command == "run":
        return _cmd_run(args.variation, args.all, args.phase, args.output_root)
    if args.command == "smoke":
        return _cmd_smoke(args.wait_for_gpu, args.gpu_max_used_mib, args.gpu_timeout_seconds, args.poll_seconds)
    raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())