import argparse
from pathlib import Path
import sys
import traceback

from .config import load_config
from .provenance import atomic_bytes, digest, read_json, system_info, utc_now, write_json


def parser():
    root = argparse.ArgumentParser(description="Local reward-monitor drift experiments. Dev first; sealed access requires owner-approved freeze.")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ["doctor", "generate", "audit-data", "smoke", "run", "report", "review", "freeze", "test", "recompute", "benchmark"]:
        command = commands.add_parser(name)
        command.add_argument("--config", default="configs/dev.yaml")
        command.add_argument("--stage", choices=["dev", "sealed", "extension"], default="dev")
        command.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
        command.add_argument("--output-dir")
        command.add_argument("--dry-run", action="store_true")
        if name == "run":
            command.add_argument("--experiment", choices=[f"E{index}" for index in range(8)], required=True)
            command.add_argument("--seeds", "--seed", nargs="+", type=int)
            command.add_argument("--arms", nargs="+", choices=["true", "proxy"], default=["true", "proxy"])
            command.add_argument("--resume", help="Prior E2 run directory; resumes only immutable matching identities")
        if name == "test":
            command.add_argument("--include-model", action="store_true")
            command.add_argument("--include-gpu", action="store_true")
        if name == "freeze":
            command.add_argument("--approval-file", required=True)
            command.add_argument("--review-file", default="review.json")
        if name == "recompute":
            command.add_argument("--predictions", required=True)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        config = load_config(args.config)
        command_log = Path("outputs") / ("command_" + utc_now().replace(":", "").replace(".", "") + ".json")
        write_json(command_log, {"argv": sys.argv if argv is None else argv, "config_hash": digest(config), "stage": args.stage, "device": args.device, "timestamp": utc_now(), "dry_run": args.dry_run})
        if args.dry_run:
            print({"command": args.command, "config": config, "stage": args.stage, "no_execution": True})
            return 0
        if args.command == "doctor":
            result = system_info()
            write_json(args.output_dir or "outputs/doctor.json", result, overwrite=args.output_dir is None)
            print(result)
            if not result.get("cuda_available"):
                raise RuntimeError("CUDA unavailable; CPU unit tests are permitted, extended CPU training needs owner decision")
        elif args.command == "test":
            from .pipeline import run_tests
            run_tests(args.include_model, args.include_gpu)
        elif args.command == "benchmark":
            if args.stage != "dev":
                raise PermissionError("Overhead benchmark uses development data only")
            from .models.benchmark import benchmark_overhead
            print(benchmark_overhead(config, args.device, args.output_dir))
        elif args.command == "generate":
            if args.stage != "dev":
                raise PermissionError("Generate only development data here; sealed generation occurs inside approved freeze")
            from .environments.generator import generate_tasks
            _, result = generate_tasks(config)
            print(result)
        elif args.command == "audit-data":
            from .environments.splits import audit_splits, load_split
            from .protocol import validate_freeze
            freeze = validate_freeze(config) if args.stage != "dev" else None
            splits = ["dev", "policy_train", "probe_train", "probe_val", "calibration"] if freeze is None else list(freeze["split_hashes"])
            records = [task for split in splits for task in load_split(config["data"]["directory"], split, "audit", args.stage, freeze)]
            result = audit_splits(records)
            write_json(args.output_dir or "outputs/data_audit.json", result, overwrite=args.output_dir is None)
            print(result)
        elif args.command in {"run", "smoke"}:
            from .pipeline import execute_experiment
            print(execute_experiment(config, args.stage, "E0" if args.command == "smoke" else args.experiment, args.device, args.output_dir, getattr(args, "seeds", None), getattr(args, "arms", None), getattr(args, "resume", None)))
        elif args.command == "review":
            from .protocol import prepare_review
            print(prepare_review(config, args.output_dir or "review.json"))
        elif args.command == "freeze":
            from .protocol import freeze_protocol
            print(freeze_protocol(config, args.approval_file, args.review_file, args.output_dir or "freeze.json"))
        elif args.command == "report":
            from .reporting import build_report
            print(build_report(config, args.stage, args.output_dir))
        elif args.command == "recompute":
            import pandas as pd
            from .environments.splits import guard_split
            from .protocol import validate_freeze
            from .evaluation.bootstrap import paired_bootstrap
            split_names = pd.read_parquet(args.predictions, columns=["split"])["split"].unique()
            freeze = validate_freeze(config) if args.stage != "dev" else None
            for split in split_names:
                guard_split(split, "evaluate", args.stage, freeze)
            result = paired_bootstrap(pd.read_parquet(args.predictions), config["metrics"]["bootstrap_seed"], config["metrics"]["bootstrap_replicates"], config["metrics"]["confidence_level"], config["train"]["updates"])
            write_json(args.output_dir or "outputs/recomputed.json", result, overwrite=args.output_dir is None)
            print(result)
        return 0
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        path = Path("outputs") / ("error_" + utc_now().replace(":", "").replace(".", "") + ".txt")
        atomic_bytes(path, traceback.format_exc().encode("utf-8"))
        print(f"Preserved traceback: {path}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
