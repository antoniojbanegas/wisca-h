#!/usr/bin/env python3
"""Command-line runner for the WISCA-H paper experiments."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

DATASETS = {
    "pavia": "paviauniversity_cnn2d_xai_wisca.py",
    "indian-pines": "indianpines_cnn2d_xai_wisca.py",
    "salinas": "salinas_cnn2d_xai_wisca.py",
    "houston-2018": "houston2018_cnn2d_xai_wisca.py",
    "houston-2013": "houston2013_cnn2d_xai_wisca.py",
    "ksc": "ksc_cnn2d_xai_wisca.py",
    "whu-longkou": "whuhilongkou_cnn2d_xai_wisca.py",
}


def run(cmd: list[str], env: dict[str, str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WISCA-H experiments and analyses")
    parser.add_argument("target", choices=["full", "datasets", "analysis", *DATASETS])
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--from-scratch", action="store_true", help="Train models and recompute XAI even if caches exist")
    parser.add_argument("--reuse-only", action="store_true", help="Fail if a required model/XAI cache is missing")
    parser.add_argument("--skip-extended", action="store_true")
    args = parser.parse_args()

    if args.from_scratch and args.reuse_only:
        parser.error("--from-scratch and --reuse-only are mutually exclusive")

    root = Path(args.project_root).resolve()
    env = os.environ.copy()
    env["WISCA_PROJECT_ROOT"] = str(root)
    env["WISCA_RUN_EXTENDED_EXPERIMENTS"] = "0" if args.skip_extended else "1"

    if args.from_scratch:
        env.update({
            "WISCA_RERUN_ONLY": "0",
            "WISCA_REUSE_MODEL": "0",
            "WISCA_REUSE_XAI": "0",
            "WISCA_RESUME_STABILITY": "0",
            "WISCA_REUSE_EXTENDED_MODELS": "0",
            "WISCA_REUSE_EXTENDED_XAI": "0",
        })
    elif args.reuse_only:
        env["WISCA_RERUN_ONLY"] = "1"
    else:
        env.setdefault("WISCA_RERUN_ONLY", "0")

    repo = Path(__file__).resolve().parent
    experiment_dir = repo / "experiments"
    analysis_dir = repo / "analysis"

    def run_dataset(key: str) -> None:
        run([sys.executable, str(experiment_dir / DATASETS[key])], env)

    if args.target in DATASETS:
        run_dataset(args.target)
        return

    if args.target in {"full", "datasets"}:
        for key in DATASETS:
            run_dataset(key)

    if args.target in {"full", "analysis"}:
        run([sys.executable, str(analysis_dir / "wisca_q1_statistical_analysis.py")], env)
        run([sys.executable, str(analysis_dir / "wiscah_extended_analysis.py")], env)


if __name__ == "__main__":
    main()
