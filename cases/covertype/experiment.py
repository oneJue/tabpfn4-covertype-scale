"""Run the TabPFN-4 scale experiment on the UCI Covertype dataset.

The split and the per-size subsamples are reconstruction-stable: one
stratified holdout is created first, and each size is sampled from the full
training split with the published seed and stratification rule. Existing
results are resumed only when their recorded protocol fingerprint proves that
they came from this exact dataset, split, sample, model, and client stack.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import fetch_covtype
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split

from .evidence import (
    DEFAULT_RESULTS_DIR,
    PROTOCOL_VERSION,
    SAMPLE_RULE,
    SEED,
    SPLIT_RULE,
    TEST_FRACTION,
    class_counts,
    dataset_sha256,
    protocol_fingerprint,
    sample_sha256,
    sha256_arrays,
    split_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def default_data_dir() -> Path:
    """Return the repository-local cache without consulting credential files."""
    configured = os.environ.get("COVERTYPE_DATA_DIR")
    return Path(configured).expanduser().resolve() if configured else REPO_ROOT / ".data"


def require_tabpfn_token() -> None:
    """Require an explicit process-environment token for billable inference."""
    if not os.environ.get("TABPFN_TOKEN"):
        raise SystemExit(
            "TABPFN_TOKEN is not set. Export it in the process environment; "
            "python -m cases.covertype.experiment does not read .env files."
        )


def api_usage_tokens() -> int | None:
    from tabpfn_client import get_api_usage

    message = get_api_usage()
    match = re.search(r"used\s+(\d+)\s+of", message)
    return int(match.group(1)) if match else None


def load_covertype(
    data_dir: Path | None = None, *, download: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    data_path = (data_dir or default_data_dir()).expanduser().resolve()
    data_path.mkdir(parents=True, exist_ok=True)
    bundle = fetch_covtype(data_home=str(data_path), download_if_missing=download)
    return bundle.data.astype(np.float32), bundle.target.astype(np.int8)


def make_split(
    data_dir: Path | None = None, *, download: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = load_covertype(data_dir, download=download)
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_FRACTION,
        random_state=SEED,
        stratify=y,
    )
    return X, y, train_idx, test_idx, indices


def sample_train_indices(
    train_idx: np.ndarray,
    y: np.ndarray,
    requested_rows: int,
    seed: int,
) -> np.ndarray:
    if requested_rows == len(train_idx):
        return np.sort(train_idx)
    if requested_rows <= 0:
        raise ValueError("Training size must be positive")
    if requested_rows > len(train_idx):
        raise ValueError(
            f"Requested {requested_rows:,} rows but only {len(train_idx):,} training rows exist"
        )
    sampled, _ = train_test_split(
        train_idx,
        train_size=requested_rows,
        random_state=seed,
        stratify=y[train_idx],
    )
    return np.sort(sampled)


def audit_protocol(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    sizes: list[int],
    seed: int = SEED,
) -> dict:
    """Recompute split/sample fingerprints and count relations without API calls."""
    full_train_rows = int(len(train_idx))
    if int(len(y)) != full_train_rows + int(len(test_idx)):
        raise AssertionError("Dataset row count does not equal train + test rows")
    if len(set(int(value) for value in train_idx) & set(int(value) for value in test_idx)):
        raise AssertionError("Train and test indices overlap")
    if sum(class_counts(y[train_idx]).values()) != full_train_rows:
        raise AssertionError("Training class counts do not cover every training row")
    if sum(class_counts(y[test_idx]).values()) != len(test_idx):
        raise AssertionError("Test class counts do not cover every test row")

    ordered_sizes = sorted({int(value) for value in sizes})
    sample_items: dict[int, dict] = {}
    sample_indices: dict[int, np.ndarray] = {}
    for requested_rows in ordered_sizes:
        run_idx = sample_train_indices(train_idx, y, requested_rows, seed)
        if len(run_idx) != requested_rows:
            raise AssertionError(
                f"Sample size mismatch: requested {requested_rows:,}, got {len(run_idx):,}"
            )
        sample_indices[requested_rows] = run_idx
        sample_items[requested_rows] = {
            "requested_rows": requested_rows,
            "actual_rows": int(len(run_idx)),
            "sample_sha256": sample_sha256(run_idx),
            "class_counts": class_counts(y[run_idx]),
            "is_full_train_split": requested_rows == full_train_rows,
            "subset_of_full_train": bool(
                set(int(value) for value in run_idx) <= set(int(value) for value in train_idx)
            ),
        }

    relations = []
    for smaller, larger in zip(ordered_sizes, ordered_sizes[1:]):
        small_set = set(int(value) for value in sample_indices[smaller])
        large_set = set(int(value) for value in sample_indices[larger])
        relations.append(
            {
                "smaller_rows": smaller,
                "larger_rows": larger,
                "intersection_rows": int(len(small_set & large_set)),
                "smaller_only_rows": int(len(small_set - large_set)),
                "larger_only_rows": int(len(large_set - small_set)),
                "is_nested": bool(small_set <= large_set),
            }
        )

    return {
        "protocol_version": PROTOCOL_VERSION,
        "dataset": "UCI Covertype",
        "dataset_rows": int(len(y)),
        "features": int(X.shape[1]),
        "classes": [int(value) for value in np.unique(y)],
        "dataset_sha256": dataset_sha256(X, y),
        "split_rule": SPLIT_RULE,
        "sample_rule": SAMPLE_RULE,
        "seed": int(seed),
        "test_fraction": TEST_FRACTION,
        "train_rows": full_train_rows,
        "test_rows": int(len(test_idx)),
        "class_counts_total": class_counts(y),
        "class_counts_train": class_counts(y[train_idx]),
        "class_counts_test": class_counts(y[test_idx]),
        "train_indices_sha256": sha256_arrays([("train_idx", train_idx, "<i8")]),
        "test_indices_sha256": sha256_arrays([("test_idx", test_idx, "<i8")]),
        "train_members_sha256": sha256_arrays([("train_idx", np.sort(train_idx), "<i8")]),
        "test_members_sha256": sha256_arrays([("test_idx", np.sort(test_idx), "<i8")]),
        "split_sha256": split_sha256(train_idx, test_idx),
        "scikit_learn_version": sklearn.__version__,
        "samples": [sample_items[size] for size in ordered_sizes],
        "sample_relations": relations,
    }


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    runs = json.loads(path.read_text())
    if not isinstance(runs, list):
        raise ValueError(f"{path} must contain a JSON list")
    return runs


def write_results(path: Path, runs: list[dict]) -> None:
    """Replace the result file atomically so interrupted writes do not corrupt it."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def evaluate_predictions(
    y_test: np.ndarray, proba: np.ndarray, classes: np.ndarray
) -> dict:
    """Compute aggregate metrics and probability/warning diagnostics without an API call."""
    proba = np.asarray(proba, dtype=np.float64)
    classes = np.asarray(classes)
    pred = classes[np.argmax(proba, axis=1)]
    n_test_errors = int(np.count_nonzero(pred != y_test))
    row_sums = proba.sum(axis=1)
    row_sum_abs_error = np.abs(row_sums - 1.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        log_loss_value = float(log_loss(y_test, proba, labels=classes))
    log_loss_warnings = [
        {"category": warning.category.__name__, "message": str(warning.message)}
        for warning in caught
    ]

    return {
        "metrics": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro")),
            "log_loss": log_loss_value,
        },
        "n_test_errors": n_test_errors,
        "test_error_rate": float(n_test_errors / len(y_test)),
        "proba_finite": bool(np.isfinite(proba).all()),
        "proba_row_sum_min": float(row_sums.min()),
        "proba_row_sum_max": float(row_sums.max()),
        "proba_row_sum_max_abs_deviation": float(row_sum_abs_error.max()),
        "proba_rows_outside_1e_6": int(np.count_nonzero(row_sum_abs_error > 1e-6)),
        "log_loss_warnings": log_loss_warnings,
    }


def run_one(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    requested_rows: int,
    model_path: str,
    api_model_version: str,
    n_estimators: int,
    full_train_rows: int,
    *,
    dataset_hash: str,
    split_hash: str,
    protocol_hash: str,
) -> dict:
    from tabpfn_client import TabPFNClassifier, estimate_cost

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    estimate = estimate_cost(
        X_train,
        X_test,
        model_version=api_model_version,
        n_estimators=n_estimators,
    ).estimated_cost
    usage_before = api_usage_tokens()

    model = TabPFNClassifier(
        model_path=model_path,
        n_estimators=n_estimators,
        random_state=SEED,
    )
    t0 = time.perf_counter()
    model.fit(X_train, y_train, description="Covertype scale comparison")
    fit_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    proba = np.asarray(model.predict_proba(X_test), dtype=np.float64)
    predict_seconds = time.perf_counter() - t1
    total_seconds = time.perf_counter() - t0

    diagnostics = evaluate_predictions(y_test, proba, np.asarray(model.classes_))
    usage_after = api_usage_tokens()
    usage_delta = (
        usage_after - usage_before
        if usage_after is not None and usage_before is not None
        else None
    )

    record = {
        "run_id": f"{model_path}-{requested_rows}-{n_estimators}est-seed{SEED}",
        "model_path": model_path,
        "api_model_version": api_model_version,
        "n_estimators": n_estimators,
        "train_rows_requested": requested_rows,
        "train_rows_actual": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_fraction_of_full_train": float(len(train_idx) / full_train_rows),
        "estimate_tokens": int(estimate),
        "usage_before": usage_before,
        "usage_after": usage_after,
        "usage_delta": usage_delta,
        "fit_seconds": float(fit_seconds),
        "predict_seconds": float(predict_seconds),
        "total_seconds": float(total_seconds),
        **diagnostics,
        "protocol_version": PROTOCOL_VERSION,
        "dataset_sha256": dataset_hash,
        "split_sha256": split_hash,
        "sample_sha256": sample_sha256(train_idx),
        "protocol_fingerprint": protocol_hash,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(record, indent=2), flush=True)
    return record


def hardware_record() -> dict:
    import tabpfn_client

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "tabpfn_client": getattr(tabpfn_client, "__version__", None),
        "hardware_note": "Remote TabPFN-4 hosted API; local machine only prepares data and scores predictions.",
    }


def parse_sizes(values: list[str], full_train_rows: int) -> list[int]:
    sizes = [full_train_rows if value == "full" else int(value) for value in values]
    if any(value <= 0 for value in sizes):
        raise argparse.ArgumentTypeError("Sizes must be positive")
    if any(value > full_train_rows for value in sizes):
        raise argparse.ArgumentTypeError(f"Sizes cannot exceed {full_train_rows:,} training rows")
    if len(sizes) != len(set(sizes)):
        raise argparse.ArgumentTypeError("Sizes must be unique")
    return sizes


def resume_state(
    existing: dict | None,
    *,
    protocol_hash: str,
    sample_hash: str,
    actual_rows: int,
    test_rows: int,
) -> str:
    if existing is None:
        return "missing"
    if (
        existing.get("protocol_fingerprint") == protocol_hash
        and existing.get("sample_sha256") == sample_hash
        and int(existing.get("train_rows_actual", -1)) == actual_rows
        and int(existing.get("test_rows", -1)) == test_rows
    ):
        return "validated"
    if not existing.get("protocol_fingerprint"):
        if (
            int(existing.get("train_rows_actual", -1)) != actual_rows
            or int(existing.get("test_rows", -1)) != test_rows
        ):
            return "legacy-row-count-mismatch"
        return "legacy-unverified"
    return "protocol-mismatch"


def build_condition_plan(
    evidence: dict,
    train_idx: np.ndarray,
    y: np.ndarray,
    test_rows: int,
    *,
    model_path: str,
    api_model_version: str,
    n_estimators: int,
    seed: int = SEED,
) -> list[dict]:
    """Build every requested size once for both audit and hosted execution."""
    conditions: list[dict] = []
    for sample in evidence["samples"]:
        requested_rows = int(sample["requested_rows"])
        run_idx = sample_train_indices(train_idx, y, requested_rows, seed)
        actual_rows = int(len(run_idx))
        current_sample_hash = sample_sha256(run_idx)
        if actual_rows != int(sample["actual_rows"]) or current_sample_hash != sample["sample_sha256"]:
            raise AssertionError(f"Sample reconstruction changed at {requested_rows:,} rows")
        current_protocol_hash = protocol_fingerprint(
            dataset_hash=evidence["dataset_sha256"],
            split_hash=evidence["split_sha256"],
            sample_hash=current_sample_hash,
            requested_rows=requested_rows,
            actual_rows=actual_rows,
            model_path=model_path,
            api_model_version=api_model_version,
            n_estimators=n_estimators,
            seed=seed,
        )
        conditions.append(
            {
                "requested_rows": requested_rows,
                "run_idx": run_idx,
                "actual_rows": actual_rows,
                "test_rows": test_rows,
                "run_id": f"{model_path}-{requested_rows}-{n_estimators}est-seed{seed}",
                "sample_hash": current_sample_hash,
                "protocol_hash": current_protocol_hash,
            }
        )
    return conditions


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def resolve_results_dir(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Path:
    """Keep hosted output isolated from the published evidence directory."""
    if args.results_dir is None:
        if not args.audit_only:
            parser.error("--results-dir is required for hosted runs; published case results are read-only")
        return DEFAULT_RESULTS_DIR

    results_dir = args.results_dir.expanduser().resolve()
    if not args.audit_only and (
        results_dir == DEFAULT_RESULTS_DIR
        or is_relative_to(results_dir, DEFAULT_RESULTS_DIR)
    ):
        parser.error(
            "--results-dir for hosted runs cannot be cases/covertype/results "
            "or one of its descendants"
        )
    return results_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["100000", "250000", "full"],
        help="Training row counts; use 'full' for all 464,809 training rows.",
    )
    parser.add_argument("--model-path", default="v4_default")
    parser.add_argument("--api-model-version", default="v4")
    parser.add_argument("--n-estimators", type=int, default=4)
    parser.add_argument("--tag", default="main")
    parser.add_argument("--force", action="store_true", help="Re-run existing conditions")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Covertype cache directory (default: repo/.data or COVERTYPE_DATA_DIR)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=(
            "Run records and audit output directory. Required for hosted runs and "
            "must be outside cases/covertype/results; audit-only defaults to "
            "cases/covertype/results for saved-evidence reads."
        ),
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Recompute data/split/sample fingerprints and print them; no API calls",
    )
    parser.add_argument(
        "--allow-legacy-resume",
        action="store_true",
        help="Explicitly skip a legacy record without protocol fingerprints",
    )
    parser.add_argument(
        "--verify-snapshot",
        action="store_true",
        help="With --audit-only, compare the reconstruction to the published protocol JSON",
    )
    args = parser.parse_args()
    if args.verify_snapshot and not args.audit_only:
        parser.error("--verify-snapshot requires --audit-only")

    results_dir = resolve_results_dir(args, parser)
    data_dir = args.data_dir.expanduser().resolve() if args.data_dir else default_data_dir()
    if not args.audit_only:
        require_tabpfn_token()
    X, y, train_idx, test_idx, _ = make_split(data_dir, download=not args.audit_only)
    full_train_rows = int(len(train_idx))
    sizes = parse_sizes(args.sizes, full_train_rows)
    evidence = audit_protocol(X, y, train_idx, test_idx, sizes)
    conditions = build_condition_plan(
        evidence,
        train_idx,
        y,
        len(test_idx),
        model_path=args.model_path,
        api_model_version=args.api_model_version,
        n_estimators=args.n_estimators,
    )

    if args.audit_only:
        if args.verify_snapshot:
            snapshot = json.loads((results_dir / "covertype_protocol.json").read_text())
            if evidence != snapshot:
                raise SystemExit("Local reconstruction differs from the published protocol snapshot")
            print("Verified protocol snapshot against local dataset", file=sys.stderr)
        existing_runs = load_results(results_dir / f"runs_{args.tag}.json")
        existing_by_id = {run["run_id"]: run for run in existing_runs}
        resume_audit = []
        for condition in conditions:
            run_id = condition["run_id"]
            existing = existing_by_id.get(run_id)
            resume_audit.append(
                {
                    "run_id": run_id,
                    "resume_state": resume_state(
                        existing,
                        protocol_hash=condition["protocol_hash"],
                        sample_hash=condition["sample_hash"],
                        actual_rows=condition["actual_rows"],
                        test_rows=condition["test_rows"],
                    ),
                    "recorded_sample_sha256": existing.get("sample_sha256") if existing else None,
                    "recorded_protocol_fingerprint": existing.get("protocol_fingerprint") if existing else None,
                    "expected_sample_sha256": condition["sample_hash"],
                    "expected_protocol_fingerprint": condition["protocol_hash"],
                }
            )
        evidence["resume_audit"] = resume_audit
        print(json.dumps(evidence, indent=2))
        return

    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"runs_{args.tag}.json"
    runs = load_results(result_path)
    by_key = {run["run_id"]: run for run in runs}

    planned: list[dict] = []
    legacy_reused = 0
    for condition in conditions:
        run_id = condition["run_id"]
        existing = by_key.get(run_id)
        state = resume_state(
            existing,
            protocol_hash=condition["protocol_hash"],
            sample_hash=condition["sample_hash"],
            actual_rows=condition["actual_rows"],
            test_rows=condition["test_rows"],
        )
        if state == "validated" and not args.force:
            print(f"skip validated existing {run_id}", flush=True)
            continue
        if state in {"legacy-unverified", "legacy-row-count-mismatch"} and not args.force:
            if args.allow_legacy_resume and state == "legacy-unverified":
                print(
                    f"WARNING: reusing legacy record {run_id} without a protocol "
                    "fingerprint; this is historical evidence, not a validated rerun.",
                    flush=True,
                )
                legacy_reused += 1
                continue
            reason = (
                "has different row counts"
                if state == "legacy-row-count-mismatch"
                else "has no protocol fingerprint"
            )
            raise SystemExit(
                f"Existing record {run_id} is legacy and {reason}. Refusing to present it as a "
                "resumed rerun. Use --force to rerun or --allow-legacy-resume to reuse it "
                "explicitly as historical evidence."
            )
        if state == "protocol-mismatch" and not args.force:
            raise SystemExit(
                f"Existing record {run_id} has a different protocol fingerprint. "
                "Use --force to rerun and replace it deliberately."
            )
        planned.append(condition)

    if not planned:
        if legacy_reused:
            print(
                f"No new runs planned; reused {legacy_reused} legacy record(s) explicitly "
                "as historical evidence.",
                flush=True,
            )
        else:
            print("All requested conditions are already validated; nothing to run.", flush=True)
        return

    require_tabpfn_token()
    meta_path = results_dir / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(
        {
            "dataset": "UCI Covertype",
            "dataset_rows": int(len(y)),
            "features": int(X.shape[1]),
            "classes": np.unique(y).astype(int).tolist(),
            "test_fraction": TEST_FRACTION,
            "seed": SEED,
            "full_train_rows": full_train_rows,
            "test_rows": int(len(test_idx)),
            "dataset_sha256": evidence["dataset_sha256"],
            "split_sha256": evidence["split_sha256"],
            "train_indices_sha256": evidence["train_indices_sha256"],
            "test_indices_sha256": evidence["test_indices_sha256"],
            "sample_rule": SAMPLE_RULE,
            "sample_sha256_by_rows": {
                str(item["requested_rows"]): item["sample_sha256"] for item in evidence["samples"]
            },
            "protocol_version": PROTOCOL_VERSION,
            "hardware": hardware_record(),
        }
    )
    temporary_meta = meta_path.with_name(meta_path.name + ".tmp")
    temporary_meta.write_text(json.dumps(meta, indent=2) + "\n")
    temporary_meta.replace(meta_path)

    for item in planned:
        requested_rows = item["requested_rows"]
        run_idx = item["run_idx"]
        marker = result_path.with_name(item["run_id"] + ".pending")
        try:
            with marker.open("x") as handle:
                handle.write(item["protocol_hash"] + "\n")
        except FileExistsError:
            raise SystemExit(
                f"Ambiguous previous request: {marker}. Check account usage before "
                "clearing the marker to retry."
            )
        record = run_one(
            X,
            y,
            run_idx,
            test_idx,
            requested_rows,
            args.model_path,
            args.api_model_version,
            args.n_estimators,
            full_train_rows,
            dataset_hash=evidence["dataset_sha256"],
            split_hash=evidence["split_sha256"],
            protocol_hash=item["protocol_hash"],
        )
        by_key[record["run_id"]] = record
        ordered = sorted(by_key.values(), key=lambda existing: existing["train_rows_requested"])
        write_results(result_path, ordered)
        marker.unlink()


if __name__ == "__main__":
    main()
