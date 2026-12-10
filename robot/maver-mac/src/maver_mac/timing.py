"""Timing analysis of a session's control.jsonl (used for the macOS timing qualification)."""
import json
from pathlib import Path


def percentiles(values, points=(50, 90, 99, 99.9)):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {}
    out = {f"p{p:g}": values[min(len(values) - 1, int(len(values) * p / 100))] for p in points}
    out.update(max=values[-1], n=len(values))
    return out


def analyze(run_dir, skip_s=5.0):
    """Control-loop timing after the first ``skip_s`` seconds (start-up warm-up)."""
    rows = [json.loads(line) for line in open(Path(run_dir) / "control.jsonl")]
    if not rows:
        return dict(error="no control rows")
    t0 = rows[0]["started_s"]
    steady = [r for r in rows if r["started_s"] - t0 >= skip_s]
    return dict(
        rows=len(rows), steady_rows=len(steady),
        duration_s=rows[-1]["started_s"] - t0,
        interval_ms=percentiles([r["interval_ms"] for r in steady]),
        work_ms=percentiles([r["timing"]["elapsed_ms"] for r in steady]),
        acceptance_ms=percentiles([r.get("previous_acceptance_ms") for r in steady]),
        budget_overruns=sum(1 for r in steady if r["timing"].get("budget_overrun")),
        intervals_over_20ms=sum(1 for r in steady if (r["interval_ms"] or 0) > 20),
        feedback_refresh_retries=sum((r.get("feedback_refresh") or {}).get("retries", 0) for r in steady),
        publication_retries=sum((r.get("publication") or {}).get("retries", 0) for r in steady),
    )


if __name__ == "__main__":
    import sys
    print(json.dumps(analyze(sys.argv[1]), indent=2))
