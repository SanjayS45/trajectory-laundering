"""Run the Jenga ablation benchmark and write the results table.

    .venv/bin/python run_ablation.py            # k=4 episodes per fault type
    .venv/bin/python run_ablation.py --k 8      # bigger, slower, tighter stats

Outputs (in ./results):
    ablation_trials.json   one record per (episode, condition)
    ablation_report.txt    the summary and per-fault tables
"""

import argparse
import os

from trajlaunder import ablation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4,
                    help="episodes per fault type (and clean)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    trials = ablation.run_benchmark(k=a.k, workers=a.workers, seed=a.seed,
                                    out_dir=a.out)
    report = ablation.format_report(trials)
    print()
    print(report)
    with open(os.path.join(a.out, "ablation_report.txt"), "w") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
