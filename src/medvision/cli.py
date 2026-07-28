"""Command-line interface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medvision.data import PATHMNIST_MD5, PATHMNIST_URL, download_pathmnist
from medvision.pipeline import AuditConfig, run_audit


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="medvision-audit",
        description="Audit imbalance, calibration, shift, and explanations on PathMNIST.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Download and verify PathMNIST.")
    download.add_argument("--output", required=True, type=Path)
    download.add_argument("--url", default=PATHMNIST_URL)
    download.add_argument("--expected-md5", default=PATHMNIST_MD5)
    download.add_argument("--force", action="store_true")

    audit = commands.add_parser("audit", help="Run the full reliability audit.")
    audit.add_argument("--data", required=True, type=Path)
    audit.add_argument("--config", required=True, type=Path)
    audit.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "download":
        target = download_pathmnist(
            args.output,
            url=args.url,
            expected_md5=args.expected_md5,
            force=args.force,
        )
        print(f"Verified PathMNIST at {target}")
        return 0
    if args.command == "audit":
        metrics = run_audit(
            data_path=args.data,
            config=AuditConfig.from_toml(args.config),
            output_dir=args.output,
        )
        summary = {
            variant: {
                metric: values["external_centre_test"][metric]
                for metric in ("accuracy", "balanced_accuracy", "macro_f1", "ece")
            }
            for variant, values in metrics["variants"].items()
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
