"""Isolated offline evaluation harness for GAIA Level-1 validation tasks.

Loads ``gaia-benchmark/GAIA`` (``2023_level1``, ``validation``) into a gitignored
``.eval_cache/`` directory outside ``data/``, stages ONLY raw attachment files
into an isolated temporary directory (never metadata or ground-truth answers),
runs ``BasicAgent``, scores responses with the official GAIA normalized
exact-match scorer, and writes JSON + Markdown reports.

Usage:
    python -m eval.run_local_eval --limit 5
    python -m eval.run_local_eval --unit4-only
    python -m eval.run_local_eval --task-ids <id1> <id2>
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import string
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from app import BasicAgent
from gaia.utils import get_hf_token, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = REPO_ROOT / ".eval_cache"
GAIA_DATASET_REPO = "gaia-benchmark/GAIA"
GAIA_DATASET_CONFIG = "2023_level1"
GAIA_DATASET_SPLIT = "validation"


# ============================================
# Official GAIA Normalized Exact-Match Scorer
# ============================================

def is_float(element: Any) -> bool:
    """Return True if ``element`` can be parsed as a finite float."""
    if element is None:
        return False
    try:
        float(element)
        return True
    except (ValueError, TypeError):
        return False


def normalize_number_str(number_str: str) -> float:
    """Strip common numeric symbols (``$``, ``%``, ``,``) and parse to float."""
    cleaned = str(number_str).strip()
    for char in ["$", "%", ","]:
        cleaned = cleaned.replace(char, "")
    try:
        return float(cleaned)
    except ValueError:
        warnings.warn(f"String '{number_str}' cannot be normalized to float.")
        return float("inf")


def split_string(s: str, char_list: list[str] | None = None) -> list[str]:
    """Split a list-like string on commas or semicolons."""
    if char_list is None:
        char_list = [",", ";"]
    pattern = f"[{''.join(re.escape(c) for c in char_list)}]"
    return re.split(pattern, s)


def normalize_str(input_str: str, remove_punct: bool = True) -> str:
    """Normalize a string by removing whitespace (and optionally punctuation) and lowercasing."""
    no_spaces = re.sub(r"\s+", "", str(input_str))
    if remove_punct:
        translator = str.maketrans("", "", string.punctuation)
        return no_spaces.lower().translate(translator)
    return no_spaces.lower()


def question_scorer(model_answer: str | None, ground_truth: str) -> bool:
    """Evaluate a predicted answer against ground truth using GAIA normalization."""
    if model_answer is None:
        model_answer = "None"
    model_answer = str(model_answer).strip()
    ground_truth = str(ground_truth).strip()

    # 1. Numeric ground truth
    if is_float(ground_truth):
        normalized_answer = normalize_number_str(model_answer)
        return normalized_answer == float(ground_truth)

    # 2. List ground truth (comma- or semicolon-separated)
    if any(char in ground_truth for char in [",", ";"]):
        gt_elems = split_string(ground_truth)
        ma_elems = split_string(model_answer)
        if len(gt_elems) != len(ma_elems):
            return False
        for ma_elem, gt_elem in zip(ma_elems, gt_elems):
            if is_float(gt_elem):
                if normalize_number_str(ma_elem) != float(gt_elem):
                    return False
            else:
                if normalize_str(ma_elem, remove_punct=False) != normalize_str(
                    gt_elem, remove_punct=False
                ):
                    return False
        return True

    # 3. Standard string ground truth
    return normalize_str(model_answer, remove_punct=True) == normalize_str(
        ground_truth, remove_punct=True
    )


# ============================================
# Dataset Loading & Raw Attachment Staging
# ============================================

def fetch_unit4_task_ids(base_url: str, timeout: int = 20) -> list[str]:
    """Fetch the 20 Unit 4 scoring API task IDs."""
    url = f"{base_url.rstrip('/')}/questions"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    return [item["task_id"] for item in payload if item.get("task_id")]


def load_gaia_validation_tasks(cache_dir: Path, token: str | None) -> list[dict[str, Any]]:
    """Load GAIA 2023 Level-1 validation tasks into ``cache_dir``."""
    try:
        from datasets import load_dataset
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "The optional `datasets` package is required for offline evaluation. "
            'Install it with: uv sync --extra eval  (or `pip install ".[eval]"`)'
        ) from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    hf_cache = cache_dir / "hf_datasets"
    files_snapshot = Path(
        snapshot_download(
            repo_id=GAIA_DATASET_REPO,
            repo_type="dataset",
            cache_dir=str(cache_dir / "hf_hub"),
            token=token,
        )
    )

    dataset = load_dataset(
        GAIA_DATASET_REPO,
        GAIA_DATASET_CONFIG,
        split=GAIA_DATASET_SPLIT,
        cache_dir=str(hf_cache),
        token=token,
    )

    tasks: list[dict[str, Any]] = []
    for row in dataset:
        raw_file_path = row.get("file_path") or ""
        resolved_source = ""
        if raw_file_path:
            candidate = Path(raw_file_path)
            if candidate.is_file():
                resolved_source = str(candidate)
            else:
                snap_candidate = files_snapshot / raw_file_path
                if snap_candidate.is_file():
                    resolved_source = str(snap_candidate)
                else:
                    val_candidate = files_snapshot / "2023" / "validation" / Path(raw_file_path).name
                    if val_candidate.is_file():
                        resolved_source = str(val_candidate)

        tasks.append(
            {
                "task_id": str(row.get("task_id", "")),
                "question": str(row.get("Question", "")),
                "file_name": str(row.get("file_name") or ""),
                "source_file_path": resolved_source,
                "ground_truth": str(row.get("Final answer", "")),
            }
        )
    return tasks


def stage_raw_attachments(tasks: list[dict[str, Any]], staging_dir: Path) -> int:
    """Copy ONLY raw attachment files into an isolated staging directory.

    Never copies metadata files or ground-truth answers. Places each file at
    ``<staging_dir>/<task_id>/<file_name>`` so ``download_task_file`` locates it
    cleanly without exposing any dataset metadata.
    """
    staged_count = 0
    for task in tasks:
        file_name = (task.get("file_name") or "").strip()
        source_path = (task.get("source_file_path") or "").strip()
        task_id = task["task_id"]
        if not file_name or not source_path:
            continue
        src = Path(source_path)
        if not src.is_file():
            continue
        safe_name = Path(file_name).name
        dest_dir = staging_dir / task_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_dir / safe_name)
        staged_count += 1
    return staged_count


# ============================================
# Reporting
# ============================================

def write_reports(
    cache_dir: Path,
    results: list[dict[str, Any]],
    elapsed_seconds: float,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Write JSON and Markdown evaluation reports to ``cache_dir``."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = cache_dir / f"results_{timestamp}.json"
    md_path = cache_dir / f"results_{timestamp}.md"

    total = len(results)
    passed = sum(1 for r in results if r["correct"])
    accuracy = (passed / total * 100.0) if total else 0.0

    summary = {
        "timestamp_utc": timestamp,
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "accuracy_pct": round(accuracy, 2),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "metadata": metadata,
        "results": results,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        f"# GAIA Local Evaluation Report ({timestamp})",
        "",
        f"- **Accuracy**: **{passed}/{total} ({accuracy:.1f}%)**",
        f"- **Elapsed**: {elapsed_seconds:.1f}s",
        f"- **Dataset**: `{GAIA_DATASET_REPO}` (`{GAIA_DATASET_CONFIG}` / `{GAIA_DATASET_SPLIT}`)",
        "",
        "| # | Task ID | File | Status | Latency (s) | Predicted | Ground Truth |",
        "|---:|---|---|---|---:|---|---|",
    ]
    for idx, r in enumerate(results, start=1):
        status = "PASS" if r["correct"] else "FAIL"
        pred = str(r["predicted"]).replace("|", "\\|").replace("\n", " ")
        gt = str(r["ground_truth"]).replace("|", "\\|").replace("\n", " ")
        fname = r["file_name"] or "-"
        lines.append(
            f"| {idx} | `{r['task_id']}` | `{fname}` | {status} | {r['latency_s']:.1f} | {pred} | {gt} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


# ============================================
# CLI Entrypoint
# ============================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run isolated offline GAIA Level-1 evaluation against BasicAgent."
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Gitignored cache & report directory (default: .eval_cache).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to config.yaml.",
    )
    parser.add_argument(
        "--unit4-only",
        action="store_true",
        help="Intersect GAIA L1 validation tasks with the live Unit 4 /questions task IDs.",
    )
    parser.add_argument(
        "--task-ids",
        nargs="+",
        default=None,
        help="Evaluate only the specified GAIA task IDs.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Number of leading tasks to skip after filtering (default: 0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of tasks to evaluate.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load tasks and stage attachments without invoking the agent.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    config = load_config(args.config)
    token = get_hf_token()

    print(f"Loading {GAIA_DATASET_REPO} ({GAIA_DATASET_CONFIG}/{GAIA_DATASET_SPLIT})...")
    tasks = load_gaia_validation_tasks(cache_dir=args.cache_dir, token=token)
    print(f"Loaded {len(tasks)} Level-1 validation tasks.")

    if args.unit4_only:
        base_url = config.get("api", {}).get(
            "base_url", "https://agents-course-unit4-scoring.hf.space"
        )
        unit4_ids = set(fetch_unit4_task_ids(base_url))
        tasks = [t for t in tasks if t["task_id"] in unit4_ids]
        print(f"Filtered to {len(tasks)} Unit 4 tasks.")

    if args.task_ids:
        wanted = set(args.task_ids)
        tasks = [t for t in tasks if t["task_id"] in wanted]
        print(f"Filtered to {len(tasks)} requested task IDs.")

    if args.offset:
        tasks = tasks[args.offset :]
    if args.limit is not None:
        tasks = tasks[: args.limit]

    if not tasks:
        print("No tasks matched the selected filters.")
        return 1

    with tempfile.TemporaryDirectory(prefix="gaia_eval_files_") as tmp_dir:
        staging_dir = Path(tmp_dir)
        staged = stage_raw_attachments(tasks, staging_dir)
        print(f"Staged {staged} raw attachment file(s) in isolated directory.")

        if args.dry_run:
            for idx, task in enumerate(tasks, start=1):
                print(
                    f"[{idx}/{len(tasks)}] {task['task_id']} "
                    f"(file={task['file_name'] or 'none'}): {task['question'][:90]}"
                )
            return 0

        agent = BasicAgent(config_path=args.config, local_files_dir=staging_dir)
        results: list[dict[str, Any]] = []
        run_start = time.perf_counter()

        for idx, task in enumerate(tasks, start=1):
            t0 = time.perf_counter()
            error = ""
            try:
                predicted = agent(
                    task["question"],
                    task_id=task["task_id"],
                    file_name=task["file_name"],
                )
            except Exception as exc:
                predicted = ""
                error = f"{type(exc).__name__}: {exc}"

            latency = time.perf_counter() - t0
            correct = (not error) and question_scorer(predicted, task["ground_truth"])
            status = "PASS" if correct else "FAIL"
            print(
                f"[{idx}/{len(tasks)}] {status} | {task['task_id']} | {latency:.1f}s | "
                f"pred={predicted!r} | gt={task['ground_truth']!r}"
            )
            results.append(
                {
                    "task_id": task["task_id"],
                    "question": task["question"],
                    "file_name": task["file_name"],
                    "predicted": predicted,
                    "ground_truth": task["ground_truth"],
                    "correct": correct,
                    "latency_s": round(latency, 2),
                    "error": error,
                }
            )

        elapsed = time.perf_counter() - run_start
        json_path, md_path = write_reports(
            cache_dir=args.cache_dir,
            results=results,
            elapsed_seconds=elapsed,
            metadata={
                "unit4_only": args.unit4_only,
                "limit": args.limit,
                "offset": args.offset,
                "staged_files": staged,
            },
        )
        passed = sum(1 for r in results if r["correct"])
        print(
            f"\nFinished: {passed}/{len(results)} "
            f"({passed / len(results) * 100.0:.1f}%) in {elapsed:.1f}s"
        )
        print(f"JSON report: {json_path}")
        print(f"Markdown report: {md_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
