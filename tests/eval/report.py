"""
Eval report — Phase 4 Batch Q.

Reads the latest results file in tests/eval/results/ and prints a detailed
comparison table. Also writes a Markdown report you can paste into your README.

Usage:
    python -m tests.eval.report                    # latest run
    python -m tests.eval.report --run 20260510T...  # specific run
"""

import argparse
import json
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"


def find_latest_results() -> Path | None:
    """Return the most recently modified run_*.json in results/, or None."""
    if not RESULTS_DIR.exists():
        return None
    candidates = sorted(RESULTS_DIR.glob("run_*.json"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def find_run(run_id: str) -> Path | None:
    """Return the path to a specific run_<id>.json, or None."""
    p = RESULTS_DIR / f"run_{run_id}.json"
    return p if p.exists() else None


def mean(xs: list[float]) -> float:
    return round(sum(xs) / len(xs), 2) if xs else 0.0


def median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return round(s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2, 2)


def lift_pct(baseline: float, swarm: float) -> str:
    if baseline == 0:
        return "n/a"
    return f"{((swarm - baseline) / baseline) * 100:+.0f}%"


def aggregate(results: list[dict]) -> dict:
    """Compute per-system means / medians and lift percentages."""
    baseline_scores = [
        r["baseline"]["score"]
        for r in results
        if r.get("baseline", {}).get("score")
    ]
    swarm_scores = [
        r["swarm"]["score"]
        for r in results
        if r.get("swarm", {}).get("score")
    ]
    baseline_elapsed = [
        r["baseline"]["elapsed_seconds"]
        for r in results
        if r.get("baseline", {}).get("elapsed_seconds") is not None
    ]
    swarm_elapsed = [
        r["swarm"]["elapsed_seconds"]
        for r in results
        if r.get("swarm", {}).get("elapsed_seconds") is not None
    ]
    swarm_warnings = [
        r["swarm"]["citation_warnings_count"]
        for r in results
        if r.get("swarm", {}).get("citation_warnings_count") is not None
    ]

    def metric(name: str, b_vals: list[int], s_vals: list[int]) -> dict:
        b_m = mean([float(x) for x in b_vals])
        s_m = mean([float(x) for x in s_vals])
        return {
            "name": name,
            "baseline_mean": b_m,
            "swarm_mean": s_m,
            "lift_pct": lift_pct(b_m, s_m),
        }

    return {
        "total_questions": len(results),
        "baseline_successes": len(baseline_scores),
        "swarm_successes": len(swarm_scores),
        "metrics": [
            metric("Accuracy",         [s["accuracy_score"] for s in baseline_scores],
                                       [s["accuracy_score"] for s in swarm_scores]),
            metric("Completeness",     [s["completeness_score"] for s in baseline_scores],
                                       [s["completeness_score"] for s in swarm_scores]),
            metric("Citation quality", [s["citation_quality_score"] for s in baseline_scores],
                                       [s["citation_quality_score"] for s in swarm_scores]),
        ],
        "baseline_avg_latency_seconds": mean(baseline_elapsed),
        "swarm_avg_latency_seconds": mean(swarm_elapsed),
        "swarm_avg_citation_warnings": mean([float(x) for x in swarm_warnings]),
    }


def print_terminal_report(agg: dict, results: list[dict]) -> None:
    print("\n" + "=" * 70)
    print("EVAL REPORT — DETAILED")
    print("=" * 70)

    print(f"\nQuestions evaluated:       {agg['total_questions']}")
    print(f"Baseline successes:        {agg['baseline_successes']}")
    print(f"Swarm successes:           {agg['swarm_successes']}")
    print(f"Avg latency baseline:      {agg['baseline_avg_latency_seconds']}s")
    print(f"Avg latency swarm:         {agg['swarm_avg_latency_seconds']}s")
    print(f"Avg citation warnings:     {agg['swarm_avg_citation_warnings']}")
    print()

    print(f"{'Metric':<20} {'Baseline':<12} {'Swarm':<12} {'Lift':<10}")
    print("-" * 70)
    for m in agg["metrics"]:
        print(f"{m['name']:<20} {m['baseline_mean']:<12} {m['swarm_mean']:<12} {m['lift_pct']:<10}")

    print("\nPer-question breakdown:")
    print("-" * 70)
    for r in results:
        q_id = r.get("question_id", "?")
        diff = r.get("difficulty", "?")
        q_preview = (r.get("question") or "")[:60]
        b = r.get("baseline", {}).get("score") or {}
        s = r.get("swarm", {}).get("score") or {}
        b_avg = round((b.get("accuracy_score", 0) + b.get("completeness_score", 0) + b.get("citation_quality_score", 0)) / 3, 1)
        s_avg = round((s.get("accuracy_score", 0) + s.get("completeness_score", 0) + s.get("citation_quality_score", 0)) / 3, 1)
        print(f"Q{q_id} ({diff:<8}) base={b_avg:<4} swarm={s_avg:<4}  {q_preview}")
    print()


def write_markdown_report(agg: dict, results: list[dict], run_path: Path) -> Path:
    md_path = run_path.with_suffix(".md")
    lines: list[str] = []
    lines.append(f"# Eval Report — `{run_path.stem}`\n")
    lines.append(f"- Questions evaluated: **{agg['total_questions']}**")
    lines.append(f"- Baseline successes: **{agg['baseline_successes']}**")
    lines.append(f"- Swarm successes: **{agg['swarm_successes']}**")
    lines.append(f"- Avg latency baseline: **{agg['baseline_avg_latency_seconds']}s**")
    lines.append(f"- Avg latency swarm: **{agg['swarm_avg_latency_seconds']}s**")
    lines.append(f"- Avg citation warnings (swarm): **{agg['swarm_avg_citation_warnings']}**\n")

    lines.append("## Aggregate scores (1-10 scale)\n")
    lines.append("| Metric | Baseline | Swarm | Lift |")
    lines.append("|---|---|---|---|")
    for m in agg["metrics"]:
        lines.append(f"| {m['name']} | {m['baseline_mean']} | {m['swarm_mean']} | {m['lift_pct']} |")
    lines.append("")

    lines.append("## Per-question breakdown\n")
    lines.append("| Q | Difficulty | Baseline avg | Swarm avg | Question |")
    lines.append("|---|---|---|---|---|")
    for r in results:
        q_id = r.get("question_id", "?")
        diff = r.get("difficulty", "?")
        q_preview = (r.get("question") or "").replace("|", "\\|")[:80]
        b = r.get("baseline", {}).get("score") or {}
        s = r.get("swarm", {}).get("score") or {}
        b_avg = round((b.get("accuracy_score", 0) + b.get("completeness_score", 0) + b.get("citation_quality_score", 0)) / 3, 1)
        s_avg = round((s.get("accuracy_score", 0) + s.get("completeness_score", 0) + s.get("citation_quality_score", 0)) / 3, 1)
        lines.append(f"| Q{q_id} | {diff} | {b_avg} | {s_avg} | {q_preview} |")
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Print/write the eval comparison report.")
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help="Specific run id (e.g. 20260510T173000). Defaults to latest.",
    )
    args = parser.parse_args()

    if args.run:
        run_path = find_run(args.run)
    else:
        run_path = find_latest_results()

    if run_path is None:
        print("No eval results found in", RESULTS_DIR, file=sys.stderr)
        sys.exit(1)

    print(f"Reading {run_path}")
    with run_path.open() as f:
        payload = json.load(f)
    results = payload["results"]

    agg = aggregate(results)
    print_terminal_report(agg, results)

    md_path = write_markdown_report(agg, results, run_path)
    print(f"\n✓ Markdown report written → {md_path}")


if __name__ == "__main__":
    main()
