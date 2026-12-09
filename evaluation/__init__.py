"""The group test: one protocol, one set of metrics, one per sample report for every model.

See docs/group_benchmark.md. The names below are imported lazily, so that
`python -m evaluation.group_test` and `python -m evaluation.results` run their module only once.
"""

_EXPORTS = {
    "build_test_datasets": "group_test",
    "load_protocol": "group_test",
    "run_test": "group_test",
    "score_batch": "group_test",
    "compare_runs": "results",
    "filter_rows": "results",
    "format_table": "results",
    "group_summary": "results",
    "load_results": "results",
}


def __getattr__(name):
    if name in _EXPORTS:
        import importlib

        return getattr(importlib.import_module(f"evaluation.{_EXPORTS[name]}"), name)
    raise AttributeError(name)


__all__ = list(_EXPORTS)
