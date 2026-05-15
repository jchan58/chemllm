"""
evaluate.py — score retrieval-augmented prediction JSONLs.

Works with output files from the retrieval_*.py Stage 2 scripts. Auto-detects
dataset (BBBP/BACE/HIV/ClinTox/Tox21) from filenames, computes accuracy,
macro F1, and parse rate per file, then prints a sorted leaderboard.

For Tox21 (12 per-assay files per combo), also produces a macro-averaged
Tox21 overall score per (model, fp, k, prompt).

Usage:
  Scan ALL 5 datasets at once (recommended):
    python evaluate.py /home/jchan51/ChemLLM/GPM/Baseline_2/property_prediction

  Or scan one dataset's results_2 directly:
    python evaluate.py /home/jchan51/ChemLLM/GPM/Baseline_2/property_prediction/Tox21/results_2

  Save full CSV:
    python evaluate.py /home/.../property_prediction --csv all_results.csv

  Limit leaderboard length:
    python evaluate.py /home/.../property_prediction --top 20

No sklearn dependency — standard library only.
"""

import argparse
import csv as csv_mod
import json
import os
import re
from collections import defaultdict
from glob import glob


# Filename pattern:
#   single-assay: {model}_{DATASET}_retrieval_{fp}_k{k}_{prompt}.jsonl
#   tox21:        {model}_Tox21_{ASSAY}_retrieval_{fp}_k{k}_{prompt}.jsonl
TOX21_ASSAY_PATTERN = (
    "NR_AR|NR_AR_LBD|NR_AhR|NR_Aromatase|NR_ER|NR_ER_LBD|NR_PPAR_gamma|"
    "SR_ARE|SR_ATAD5|SR_HSE|SR_MMP|SR_p53"
)
FP_PATTERN = "maccs|ecfp2|ecfp4|ecfp6|fcfp4|atompair|torsion|rdkit"

FILE_RE = re.compile(
    r"^(?P<model>.+?)_"
    r"(?P<dataset>BBBP|BACE|HIV|ClinTox|Tox21)"
    rf"(?:_(?P<assay>{TOX21_ASSAY_PATTERN}))?"
    r"_retrieval_"
    rf"(?P<fp>{FP_PATTERN})"
    r"_k(?P<k>\d+)"
    r"_(?P<prompt>zero_shot|cot)\.jsonl$"
)

DATASET_ORDER = ["BBBP", "BACE", "HIV", "ClinTox", "Tox21"]


def normalize_label(x):
    """Convert any label representation to '1'/'0' or None if unrecognized."""
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in {"1", "1.0", "yes", "y", "true", "positive", "active"}:
        return "1"
    if s in {"0", "0.0", "no", "n", "false", "negative", "inactive"}:
        return "0"
    return None


def compute_metrics(rows):
    """Returns {n, n_parsed, parse_rate, accuracy, macro_f1} or None."""
    pairs = []
    for r in rows:
        truth = normalize_label(r.get("true_label"))
        if truth is None:
            continue
        pred = normalize_label(r.get("predicted_label"))
        pairs.append((pred, truth))

    if not pairs:
        return None

    n_total = len(pairs)
    parsed_pairs = [(p, t) for p, t in pairs if p is not None]
    n_parsed = len(parsed_pairs)
    parse_rate = n_parsed / n_total if n_total else 0.0

    if n_parsed == 0:
        return {"n": n_total, "n_parsed": 0, "parse_rate": 0.0,
                "accuracy": 0.0, "macro_f1": 0.0}

    correct = sum(1 for p, t in parsed_pairs if p == t)
    accuracy = correct / n_parsed

    f1s = []
    for cls in ("0", "1"):
        tp = sum(1 for p, t in parsed_pairs if p == cls and t == cls)
        fp = sum(1 for p, t in parsed_pairs if p == cls and t != cls)
        fn = sum(1 for p, t in parsed_pairs if p != cls and t == cls)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
    macro_f1 = sum(f1s) / len(f1s)

    return {"n": n_total, "n_parsed": n_parsed, "parse_rate": parse_rate,
            "accuracy": accuracy, "macro_f1": macro_f1}


def score_file(path):
    """Returns (info_dict, metrics_dict) or (None, None) if unscorable."""
    name = os.path.basename(path)
    m = FILE_RE.match(name)
    if not m:
        return None, None

    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    metrics = compute_metrics(rows)
    if metrics is None:
        return None, None

    info = {
        "file": name,
        "model": m.group("model"),
        "dataset": m.group("dataset"),
        "assay": m.group("assay"),    # None for non-Tox21
        "fp": m.group("fp"),
        "k": int(m.group("k")),
        "prompt": m.group("prompt"),
    }
    return info, metrics


def aggregate_tox21(rows):
    """Macro-average Tox21 across 12 assays for each (model, fp, k, prompt)."""
    groups = defaultdict(list)
    for r in rows:
        if r["dataset"] != "Tox21":
            continue
        key = (r["model"], r["fp"], r["k"], r["prompt"])
        groups[key].append(r)

    aggregated = []
    for (model, fp, k, prompt), group in groups.items():
        n_assays = len(group)
        aggregated.append({
            "file": f"<aggregated {n_assays} assays>",
            "model": model,
            "dataset": "Tox21",
            "assay": "MACRO_AVG",
            "fp": fp,
            "k": k,
            "prompt": prompt,
            "n": sum(g["n"] for g in group),
            "n_parsed": sum(g["n_parsed"] for g in group),
            "parse_rate": sum(g["parse_rate"] for g in group) / n_assays,
            "accuracy": sum(g["accuracy"] for g in group) / n_assays,
            "macro_f1": sum(g["macro_f1"] for g in group) / n_assays,
        })
    return aggregated


def print_leaderboard(rows, top=10, title=""):
    if title:
        print(f"\n=== {title} ===")
    if not rows:
        print("  (no rows)")
        return

    rows = sorted(rows, key=lambda r: -r["accuracy"])[:top]
    model_w = max(8, min(30, max(len(r["model"]) for r in rows)))
    fp_w = max(4, max(len(r["fp"]) for r in rows))

    header = (
        f"  {'model':<{model_w}}  {'fp':<{fp_w}}  {'k':>2}  {'prompt':<9}  "
        f"{'acc%':>5}  {'F1':>5}  {'parse%':>6}  {'n':>5}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in rows:
        print(
            f"  {r['model']:<{model_w}}  "
            f"{r['fp']:<{fp_w}}  "
            f"{r['k']:>2}  "
            f"{r['prompt']:<9}  "
            f"{r['accuracy']*100:>5.1f}  "
            f"{r['macro_f1']:>5.3f}  "
            f"{r['parse_rate']*100:>6.1f}  "
            f"{r['n_parsed']:>5}"
        )


def discover_results_dirs(root):
    """
    If `root` itself contains *.jsonl files, return [root].
    Otherwise look for */results_2/ subdirectories and return those.
    """
    if not os.path.isdir(root):
        return []
    if glob(os.path.join(root, "*.jsonl")):
        return [root]
    dirs = sorted(glob(os.path.join(root, "*", "results_2")))
    dirs = [d for d in dirs if os.path.isdir(d) and glob(os.path.join(d, "*.jsonl"))]
    return dirs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root",
        help="Either a single results directory, OR a parent containing "
             "{BBBP,BACE,HIV,ClinTox,Tox21}/results_2/ subdirectories.",
    )
    parser.add_argument("--csv", default=None, help="Save full per-file results to CSV")
    parser.add_argument("--top", type=int, default=10, help="Rows per leaderboard")
    args = parser.parse_args()

    dirs = discover_results_dirs(args.root)
    if not dirs:
        print(f"ERROR: no jsonl files found under {args.root}")
        return

    print(f"Found {len(dirs)} results director{'ies' if len(dirs) != 1 else 'y'}:")
    for d in dirs:
        n = len(glob(os.path.join(d, "*.jsonl")))
        print(f"  {d}  ({n} files)")

    all_rows = []
    skipped = []
    for d in dirs:
        for path in sorted(glob(os.path.join(d, "*.jsonl"))):
            info, metrics = score_file(path)
            if info is None:
                skipped.append(os.path.basename(path))
                continue
            all_rows.append({**info, **metrics, "_dir": d})

    if skipped:
        print(f"\nSkipped {len(skipped)} files (couldn't parse name or no scorable rows).")
        for n in skipped[:5]:
            print(f"  {n}")
        if len(skipped) > 5:
            print(f"  ... ({len(skipped) - 5} more)")

    if not all_rows:
        print("No scorable files found.")
        return

    by_dataset = defaultdict(list)
    for r in all_rows:
        by_dataset[r["dataset"]].append(r)

    # Print per-dataset leaderboards in canonical order
    for dataset in DATASET_ORDER:
        if dataset not in by_dataset:
            continue
        if dataset == "Tox21":
            # Skip per-assay table (504 rows is too noisy) — show macro-avg
            aggregated = aggregate_tox21(by_dataset["Tox21"])
            print_leaderboard(aggregated, top=args.top,
                              title="Tox21 (macro-averaged across 12 assays)")
            all_rows.extend(aggregated)
        else:
            print_leaderboard(by_dataset[dataset], top=args.top, title=dataset)

    # Best combo per dataset
    print("\n=== BEST PER DATASET ===")
    best_rows = []
    for dataset in DATASET_ORDER:
        rows = by_dataset.get(dataset, [])
        if dataset == "Tox21":
            rows = aggregate_tox21(rows)
        if not rows:
            continue
        best = max(rows, key=lambda r: r["accuracy"])
        best_rows.append(best)
    print_leaderboard(best_rows, top=20, title="")

    # CSV export
    if args.csv:
        keys = ["file", "model", "dataset", "assay", "fp", "k", "prompt",
                "n", "n_parsed", "parse_rate", "accuracy", "macro_f1"]
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv_mod.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in all_rows:
                writer.writerow({k: r.get(k, "") for k in keys})
        print(f"\nSaved CSV: {args.csv}  ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()