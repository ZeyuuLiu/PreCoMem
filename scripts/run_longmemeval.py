"""Reproduce LongMemEval numbers (Table 1, Table 2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.longmemeval import LongMemEvalLoader  # noqa: E402
from scripts._runner import RunnerSettings, parse_common_args, run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PreCoMem on LongMemEval")
    args = parse_common_args(parser)
    seeds = [int(s) for s in (args.seeds or "13,42,1234").split(",")]
    settings = RunnerSettings(
        benchmark="longmemeval",
        backbone=args.backbone or "gpt-4.1",
        config_path=args.config,
        data_path=args.data,
        out_dir=args.out_dir,
        seeds=seeds,
        limit=args.limit,
        skip_judge=args.skip_judge,
        judge_primary=args.judge_primary,
        judge_aux=[s for s in args.judge_aux.split(",") if s],
    )
    samples = LongMemEvalLoader.load(args.data)
    run("longmemeval", samples, settings)


if __name__ == "__main__":
    main()
