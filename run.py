#!/usr/bin/env python3
"""Run one stage of the experiments for one or more models, on one GPU.

    python run.py prepare   --models qwen3-vl-4b
    python run.py traces    --models qwen3-vl-4b --gpu 0
    python run.py placement --models qwen3-vl-4b --gpu 0

Any other option goes to the stage itself; see `python -m anchoring.stages.placement --help`. docs/experiments.md gives the
order of the stages, and which table or figure each one produces.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Stage name -> module in anchoring/stages/ and its fixed options.
STAGES = {
    "prepare": ("prepare", []),
    "traces": ("traces", []),
    "placement": ("placement", []),
    "strategies": ("strategies", []),
    "strategies-200": ("strategies", ["--subset"]),
    "probe": ("probe", []),
    "steering": ("steering", []),
    "later-cuts": ("later_cuts", []),
    "likelihood": ("likelihood", []),
    "mediation": ("mediation", []),
    "natural": ("natural", []),
    "natural-detection": ("natural_detection", []),
}


def main():
    models = [entry["slug"] for entry in json.loads((ROOT / "configs/models.json").read_text(encoding="utf-8"))["models"]]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--models", nargs="+", required=True, metavar="MODEL", choices=[*models, "all"],
                        help=f"all, or any of: {', '.join(models)}")
    parser.add_argument("--gpu", help="index or UUID of the GPU to use, as in nvidia-smi")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    args, options = parser.parse_known_args()
    chosen = models if "all" in args.models else args.models
    module, fixed = STAGES[args.stage]
    command = [sys.executable, "-m", f"anchoring.stages.{module}", *fixed, *options]
    env = dict(os.environ)
    if args.stage == "prepare":
        env["CUDA_VISIBLE_DEVICES"] = ""
        commands = [[*command, "--models", *chosen]]
    else:
        if args.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = args.gpu
        elif not env.get("CUDA_VISIBLE_DEVICES") and not args.dry_run:
            parser.error("choose a GPU with --gpu, for example --gpu 0")
        commands = [[*command, "--model", model] for model in chosen]
    for command in commands:
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            result = subprocess.run(command, cwd=ROOT, env=env)
            if result.returncode:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
