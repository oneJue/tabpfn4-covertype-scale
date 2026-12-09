"""Protocol fingerprints and publication-evidence checks for Covertype.

This module is deliberately independent of data loading and hosted inference so
that report rendering can audit saved records without importing the runner.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn

CASE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CASE_ROOT.parents[1]
DEFAULT_RESULTS_DIR = CASE_ROOT / "results"

SEED = 42
TEST_FRACTION = 0.20
PROTOCOL_VERSION = "covertype-scale-v2"
SPLIT_RULE = "sklearn train_test_split(test_size=0.20, random_state=42, stratify=y)"
SAMPLE_RULE = (
    "sklearn train_test_split(train_size=requested_rows, random_state=42, "
    "stratify=y[train_idx]); sorted indices"
)


def sha256_arrays(parts: list[tuple[str, np.ndarray, str]]) -> str:
    """Hash labelled arrays with explicit dtypes and shapes, portable across hosts."""
    digest = hashlib.sha256()
    for label, array, dtype in parts:
        payload = np.ascontiguousarray(np.asarray(array).astype(dtype, copy=False))
        digest.update(label.encode("ascii"))
        digest.update(b"\0")
        digest.update(np.asarray(payload.shape, dtype="<i8").tobytes())
        digest.update(payload.tobytes())
    return digest.hexdigest()


def dataset_sha256(X: np.ndarray, y: np.ndarray) -> str:
    return sha256_arrays([("X", X, "<f4"), ("y", y, "<i1")])


def split_sha256(train_idx: np.ndarray, test_idx: np.ndarray) -> str:
    return sha256_arrays([("train_idx", train_idx, "<i8"), ("test_idx", test_idx, "<i8")])


def sample_sha256(run_idx: np.ndarray) -> str:
    return sha256_arrays([("sample_idx", run_idx, "<i8")])


def class_counts(target: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(target, return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def protocol_fingerprint(
    *,
    dataset_hash: str,
    split_hash: str,
    sample_hash: str,
    requested_rows: int,
    actual_rows: int,
    model_path: str,
    api_model_version: str,
    n_estimators: int,
    seed: int,
) -> str:
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_sha256": dataset_hash,
        "split_sha256": split_hash,
        "sample_sha256": sample_hash,
        "requested_rows": requested_rows,
        "actual_rows": actual_rows,
        "model_path": model_path,
        "api_model_version": api_model_version,
        "n_estimators": n_estimators,
        "seed": seed,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_errors(run: dict) -> int:
    """Derive aggregate test errors from the integer test size and accuracy."""
    rows = int(run["test_rows"])
    accuracy = float(run["metrics"]["accuracy"])
    errors = int(round(rows * (1.0 - accuracy)))
    if not 0 <= errors <= rows or not np.isclose(accuracy, 1 - errors / rows, rtol=0, atol=1e-12):
        raise ValueError(f"Accuracy does not imply an integer error count: {run['run_id']}")
    return errors


def require_publication_evidence(results_dir: Path) -> None:
    """Reject fresh hosted output that lacks the frozen publication bundle."""
    required = ("covertype_protocol.json", "runs_main.json", "runs_baseline35.json")
    missing = [name for name in required if not (results_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Offline publication-evidence bundle is incomplete in {results_dir}: "
            f"missing {', '.join(missing)}. Fresh hosted output does not create the "
            "protocol snapshot and is not a publication-report input."
        )


def load_protocol_evidence(
    runs: list[dict], results_dir: Path = DEFAULT_RESULTS_DIR
) -> tuple[dict | None, str | None]:
    # Frozen reconstruction, not execution-time evidence. No dataset access here.
    snapshot_path = results_dir / "covertype_protocol.json"
    if not snapshot_path.exists():
        raise FileNotFoundError(
            f"Publication evidence snapshot missing: {snapshot_path}. "
            "Fresh hosted output does not create this snapshot; render only an offline "
            "publication-evidence copy that contains covertype_protocol.json."
        )
    evidence = json.loads(snapshot_path.read_text())
    expected_sizes = [100000, 250000, evidence["train_rows"]]
    if [s["actual_rows"] for s in evidence["samples"]] != expected_sizes:
        raise ValueError("Incomplete protocol snapshot")
    for model in ("v4_default", "v3.5_default"):
        group = [r for r in runs if r["model_path"] == model]
        if sorted(r["train_rows_actual"] for r in group) != expected_sizes:
            raise ValueError(f"Incomplete or duplicated publication matrix: {model}")
        for r in group:
            n = r["train_rows_actual"]
            if (
                r["run_id"] != f"{model}-{n}-4est-seed42"
                or r["n_estimators"] != 4
                or n != r["train_rows_requested"]
                or r["test_rows"] != evidence["test_rows"]
                or r["usage_after"] - r["usage_before"] != r["usage_delta"]
            ):
                raise ValueError(f"Invalid publication condition: {r['run_id']}")
    if len(runs) != 6:
        raise ValueError("Expected exactly six published records")
    return evidence, None


def expected_samples(evidence: dict | None) -> dict[int, dict]:
    if not evidence:
        return {}
    return {int(item["requested_rows"]): item for item in evidence["samples"]}


def run_evidence_status(run: dict, evidence: dict | None) -> str:
    if evidence is None:
        return "not recomputed"
    sample = expected_samples(evidence).get(int(run["train_rows_requested"]))
    if sample is None:
        return "size missing from audit"
    recorded_sample = run.get("sample_sha256")
    if not recorded_sample:
        return "legacy: no sample hash"
    if recorded_sample != sample["sample_sha256"]:
        return "sample hash mismatch"
    if not run.get("protocol_fingerprint"):
        return "partial: sample hash only"
    expected = protocol_fingerprint(
        dataset_hash=evidence["dataset_sha256"],
        split_hash=evidence["split_sha256"],
        sample_hash=sample["sample_sha256"],
        requested_rows=int(run["train_rows_requested"]),
        actual_rows=int(run["train_rows_actual"]),
        model_path=str(run.get("model_path", "")),
        api_model_version=str(run.get("api_model_version", "")),
        n_estimators=int(run["n_estimators"]),
        seed=int(evidence["seed"]),
    )
    return "validated" if run.get("protocol_fingerprint") == expected else "fingerprint mismatch"


def display_path(path: Path) -> str:
    """Prefer a repository-relative path in generated Markdown."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()
