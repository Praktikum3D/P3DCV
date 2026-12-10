"""Read, filter, group and compare the per sample results of `run_test`. No pandas needed.

    from evaluation.results import load_results, filter_rows, group_summary, compare_runs

    rows = load_results("~/runs/test/my-run")                 # the folder or its samples.csv
    fish = filter_rows(rows, gt_model="fisheye", fov_gt_deg=lambda f: f > 150)
    print(format_table(group_summary(fish, by=["camera_id"])))
    print(format_table(compare_runs({"a": dir_a, "b": dir_b}, by="gt_model", metric="psnr")))

or from the shell:

    python -m evaluation.results summarize ~/runs/test/my-run --by gt_model environment
    python -m evaluation.results summarize ~/runs/test/my-run --where gt_model=ucm --by camera_id
    python -m evaluation.results compare ~/runs/test/a ~/runs/test/b --by camera_id --metric fov_err_deg
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

DEFAULT_METRICS = (
    "psnr", "ssim", "lpips", "fov_err_deg", "ray_err_deg", "RPA@5", "RPA@15", "RPA@30", "AUC@30",
)
"""Columns a summary reports by default (those present in the rows)."""

ID_COLUMNS = (
    "sample_id", "run", "source", "environment", "trajectory", "camera_id", "frames",
    "gt_model", "pred_model",
)


def _parse(value: str) -> Any:
    if value == "":
        return None
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() and "." not in value and "e" not in value.lower() else number


def load_results(path: str) -> List[Dict[str, Any]]:
    """Rows of a `samples.csv` (pass the file or the run folder)."""
    path = os.path.expanduser(path)
    if os.path.isdir(path):
        path = os.path.join(path, "samples.csv")
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return [{k: (v if k in ID_COLUMNS else _parse(v)) for k, v in row.items()} for row in csv.DictReader(handle)]


Condition = Union[Any, Sequence[Any], Callable[[Any], bool]]


def _matches(value: Any, condition: Condition) -> bool:
    if callable(condition):
        return bool(condition(value))
    if isinstance(condition, (list, tuple, set)):
        return value in condition
    return value == condition


def filter_rows(rows: Iterable[Mapping[str, Any]], **conditions: Condition) -> List[Dict[str, Any]]:
    """Rows whose columns match every condition: a value, a list of values, or a predicate.
    Column names with characters such as @ go through ``filter_rows(rows, **{"RPA@5": ...})``."""
    return [dict(r) for r in rows if all(_matches(r.get(k), c) for k, c in conditions.items())]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def group_summary(
    rows: Sequence[Mapping[str, Any]],
    by: Union[str, Sequence[str]] = (),
    metrics: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """One row per group with the mean of each metric over its samples, plus ``n`` (samples in the
    group) and ``n_<metric>`` when some samples of the group have no finite value for it."""
    by = [by] if isinstance(by, str) else list(by)
    if metrics is None:
        present = set().union(*(r.keys() for r in rows)) if rows else set()
        metrics = [m for m in DEFAULT_METRICS if m in present]
    groups: "OrderedDict[tuple, List[Mapping[str, Any]]]" = OrderedDict()
    for row in sorted(rows, key=lambda r: tuple(str(r.get(k)) for k in by)):
        groups.setdefault(tuple(row.get(k) for k in by), []).append(row)
    out = []
    for key, members in groups.items():
        entry: Dict[str, Any] = dict(zip(by, key))
        entry["n"] = len(members)
        for metric in metrics:
            values = [float(r[metric]) for r in members if _is_number(r.get(metric))]
            entry[metric] = sum(values) / len(values) if values else float("nan")
            if len(values) != len(members):
                entry[f"n_{metric}"] = len(values)
        out.append(entry)
    return out


def compare_runs(
    runs: Mapping[str, Union[str, Sequence[Mapping[str, Any]]]],
    by: Union[str, Sequence[str]] = "camera_id",
    metric: str = "psnr",
) -> List[Dict[str, Any]]:
    """Mean of one metric per group, one column per run, on the samples ALL runs have (joined on
    sample_id), so a run that skipped or failed samples is not compared on different data."""
    loaded = {name: (load_results(r) if isinstance(r, str) else list(r)) for name, r in runs.items()}
    common = set.intersection(*(set(str(r["sample_id"]) for r in rows) for rows in loaded.values()))
    by = [by] if isinstance(by, str) else list(by)
    table: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
    for name, rows in loaded.items():
        kept = [r for r in rows if str(r["sample_id"]) in common]
        for entry in group_summary(kept, by, [metric]):
            key = tuple(entry[k] for k in by)
            row = table.setdefault(key, {**{k: entry[k] for k in by}, "n": entry["n"]})
            row[name] = entry[metric]
    return list(table.values())


def format_table(rows: Sequence[Mapping[str, Any]], digits: int = 4) -> str:
    """Markdown table of summary rows."""
    if not rows:
        return "(no rows)"
    columns: List[str] = []
    for row in rows:
        columns += [c for c in row if c not in columns]

    def cell(value: Any) -> str:
        if isinstance(value, float):
            return "nan" if not math.isfinite(value) else f"{value:.{digits}f}"
        return "" if value is None else str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(r.get(c)) for c in columns) + " |" for r in rows]
    return "\n".join(lines)


def _parse_where(items: Sequence[str]) -> Dict[str, Condition]:
    conditions: Dict[str, Condition] = {}
    for item in items:
        key, _, value = item.partition("=")
        values = [_parse(v) for v in value.split(",")]
        conditions[key] = values if len(values) > 1 else values[0]
    return conditions


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Summarise or compare run_test results")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("run")
    s.add_argument("--by", nargs="*", default=["gt_model"])
    s.add_argument("--where", nargs="*", default=[], help="column=value[,value...]")
    s.add_argument("--metrics", nargs="*")
    c = sub.add_parser("compare")
    c.add_argument("runs", nargs="+")
    c.add_argument("--by", nargs="*", default=["camera_id"])
    c.add_argument("--metric", default="psnr")
    c.add_argument("--where", nargs="*", default=[])
    args = parser.parse_args(argv)

    if args.command == "summarize":
        rows = filter_rows(load_results(args.run), **_parse_where(args.where))
        print(format_table(group_summary(rows, args.by, args.metrics)))
    else:
        where = _parse_where(args.where)
        runs = {os.path.basename(os.path.normpath(r)): filter_rows(load_results(r), **where) for r in args.runs}
        print(format_table(compare_runs(runs, args.by, args.metric)))


if __name__ == "__main__":
    main()
