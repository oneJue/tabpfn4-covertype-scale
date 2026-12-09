"""Prepare, quote, run, and verify the NYC yellow-taxi ETA experiment.

Run from the repository root:

    python -m cases.taxi.experiment prepare
    python -m cases.taxi.experiment quote
    python -m cases.taxi.experiment run --output DIR --cache DIR
    python -m cases.taxi.experiment report --output DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import DEFAULT_DATA, DEFAULT_RESULTS, RUN_IDS, prepare_dataset
from .predict import estimate_tokens, model_family, run
from .report import verify_output


def _is_within(path: Path, root: Path) -> bool:
    resolved = path.expanduser().resolve()
    return resolved == root or root in resolved.parents


def _validate_run_paths(
    parser: argparse.ArgumentParser, output: Path | None, cache: Path | None
) -> None:
    if output is None:
        parser.error("run requires an explicit --output DIR")
    if cache is None:
        parser.error("run requires an explicit --cache DIR")
    published = DEFAULT_RESULTS.resolve()
    if _is_within(output, published):
        parser.error(f"--output must be outside the published case results: {published}")
    if _is_within(cache, published):
        parser.error(f"--cache must be outside the published case results: {published}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "quote", "run", "report"])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="checkpoint directory; required for run",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="results directory; defaults to cases/taxi/results for report, required for run",
    )
    parser.add_argument("--ids", nargs="+", choices=RUN_IDS, default=RUN_IDS)
    args = parser.parse_args(argv)

    if args.command == "report":
        verify_output(args.output or DEFAULT_RESULTS)
        return
    if args.command == "run":
        _validate_run_paths(parser, args.output, args.cache)

    data = prepare_dataset(args.data)
    if args.command == "prepare":
        print(json.dumps(data.manifest, indent=2))
        return
    if args.command == "quote":
        quotes = {
            run_id: estimate_tokens(
                len(data.row_ids[run_id]), model_family(run_id), len(data.test)
            )
            for run_id in args.ids
            if run_id != "route_mean"
        }
        print(
            json.dumps(
                {"estimated_tokens": quotes, "total": sum(quotes.values())},
                indent=2,
            )
        )
        return
    run(data, args.output, args.cache, args.ids)


if __name__ == "__main__":
    main()
