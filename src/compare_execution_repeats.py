"""Compare the primary run with a separately completed execution.

This is descriptive execution-to-execution comparison code; it does not pool
the auxiliary run into the paper's primary three-seed estimates.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

KEYS = ("model", "seed", "aqi_included", "imputation_scope")
METRICS = ("accuracy", "f1_weighted", "f1_macro")


def read_runs(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {tuple(row[key] for key in KEYS): row for row in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", required=True)
    parser.add_argument("--repeat", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    primary, repeat = read_runs(args.primary), read_runs(args.repeat)
    if not primary or primary.keys() != repeat.keys():
        raise ValueError("Runs must contain the same nonempty matched cells")

    differences = []
    for key in sorted(primary):
        row = dict(zip(KEYS, key))
        for metric in METRICS:
            row[f"{metric}_primary"] = float(primary[key][metric])
            row[f"{metric}_repeat"] = float(repeat[key][metric])
            row[f"{metric}_repeat_minus_primary"] = (
                row[f"{metric}_repeat"] - row[f"{metric}_primary"])
        differences.append(row)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "execution_repeat_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=differences[0].keys())
        writer.writeheader()
        writer.writerows(differences)

    summary = {"matched_cells": len(differences), "metrics": {}}
    for model in sorted({row["model"] for row in differences}):
        summary["metrics"][model] = {}
        for metric in METRICS:
            deltas = [row[f"{metric}_repeat_minus_primary"]
                      for row in differences if row["model"] == model]
            summary["metrics"][model][metric] = {
                "mean_absolute_difference": statistics.mean(map(abs, deltas)),
                "maximum_absolute_difference": max(map(abs, deltas)),
                "mean_signed_difference": statistics.mean(deltas),
            }
    (out / "execution_repeat_comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
