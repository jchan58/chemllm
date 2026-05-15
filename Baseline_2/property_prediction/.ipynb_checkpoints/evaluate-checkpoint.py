"""
evaluate_retrieval.py — Summarize retrieval-augmented LLM results.

Walks {base}/{task}/results/*.jsonl and computes accuracy + macro F1 per
(task, model, fingerprint, k, prompt_type) configuration. Tox21 results
are aggregated as mean accuracy across the 12 assays.

Prints 4 Markdown tables answering:

  1. Best fingerprint per task (aggregated across models, k, prompts)
  2. Best k per task (aggregated across models, fingerprints, prompts)
  3. Best overall (model, fp, k, prompt) per task — single winner
  4. Best (fp, k, prompt) per (task, model) — detailed view

Conventions:
  - Unparseable predictions count as wrong.
  - Tied configurations are all shown (within 0.05 percentage points).
  - Filename format expected (binary tasks):
      {model}_{TASK}_retrieval_{fp}_k{k}_{prompt}.jsonl
    Tox21 (per-assay):
      {model}_Tox21_{assay_slug}_retrieval_{fp}_k{k}_{prompt}.jsonl

Usage:
    python evaluate_retrieval.py
    python evaluate_retrieval.py --base /path/to/property_prediction
    python evaluate_retrieval.py --task BBBP
    python evaluate_retrieval.py --model llama
"""

import argparse
import json
import os
import re
import statistics
from collections import defaultdict


BASE_DEFAULT = "/home/jchan51/ChemLLM/GPM/Baseline_2/property_prediction"

RESULTS_DIRNAME = "results"

TASKS = ["BBBP", "BACE", "HIV", "ClinTox", "Tox21"]

TOX21_ASSAYS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]

FINGERPRINTS = ["maccs", "ecfp2", "ecfp4", "ecfp6", "fcfp4",
                "atompair", "torsion", "rdkit"]

# Build a regex over fingerprints (longest first so ecfp6 doesn't match inside ecfp64)
FP_ALT = "|".join(sorted(FINGERPRINTS, key=len, reverse=True))

# Binary task filename: {model}_{TASK}_retrieval_{fp}_k{k}_{prompt}.jsonl
BINARY_FILE_RE = re.compile(
    rf"^(?P<model>.+?)_(?P<dataset>BBBP|BACE|HIV|ClinTox)"
    rf"_retrieval_(?P<fp>{FP_ALT})_k(?P<k>\d+)_(?P<prompt>.+)\.jsonl$"
)

# Tox21 filename: {model}_Tox21_{assay_slug}_retrieval_{fp}_k{k}_{prompt}.jsonl
TOX21_FILE_RE = re.compile(
    rf"^(?P<model>.+?)_Tox21_(?P<assay>[A-Za-z0-9_]+)"
    rf"_retrieval_(?P<fp>{FP_ALT})_k(?P<k>\d+)_(?P<prompt>.+)\.jsonl$"
)

# Threshold for ties (in accuracy percentage points)
TIE_THRESHOLD_PCT = 0.05


# =========================
# Metric computation
# =========================
def normalize_label(x):
    if x is None:
        return None
    s = str(x).strip().lower()
    if s in {"1", "1.0", "yes", "y", "true", "positive", "active"}:
        return "1"
    if s in {"0", "0.0", "no", "n", "false", "negative", "inactive"}:
        return "0"
    return None


def compute_metrics(rows):
    """Accuracy + macro F1 + parse rate. Unparseable predictions count as wrong."""
    cm = defaultdict(int)
    n_parsed = 0
    n_unparsed = 0
    for r in rows:
        t = normalize_label(r.get("true_label"))
        p = normalize_label(r.get("predicted_label"))
        if t is None:
            continue
        if p is None:
            cm[(t, "?")] += 1
            n_unparsed += 1
        else:
            cm[(t, p)] += 1
            n_parsed += 1

    n_scored = n_parsed + n_unparsed
    if n_scored == 0:
        return None

    correct = cm[("1", "1")] + cm[("0", "0")]
    accuracy = correct / n_scored

    def f1_for_class(cls):
        other = "1" if cls == "0" else "0"
        tp = cm[(cls, cls)]
        fn = cm[(cls, other)] + cm[(cls, "?")]
        fp = cm[(other, cls)]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    macro_f1 = (f1_for_class("1") + f1_for_class("0")) / 2
    parse_rate = n_parsed / n_scored

    return {
        "n": n_scored,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "parse_rate": parse_rate,
    }


# =========================
# Discovery + loading
# =========================
def parse_filename(fname, task):
    if task == "Tox21":
        m = TOX21_FILE_RE.match(fname)
        if not m:
            return None
        info = m.groupdict()
        info["task"] = "Tox21"
        info["assay"] = info["assay"].replace("_", "-")
        info["k"] = int(info["k"])
        return info
    m = BINARY_FILE_RE.match(fname)
    if not m:
        return None
    info = m.groupdict()
    info["task"] = info["dataset"]
    info["assay"] = None
    info["k"] = int(info["k"])
    return info


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def collect_results(base_dir, task_filter=None, model_filter=None):
    """
    Walk results directories and return a dict keyed by
    (task, model, fp, k, prompt) -> metrics dict.

    For Tox21, metrics are aggregated as the mean across the 12 assays.
    """
    # First pass: gather per-file (assay-level for Tox21) metrics
    per_file = []  # list of (info dict, metrics)
    n_loaded = 0
    for task in TASKS:
        if task_filter and task != task_filter:
            continue
        dir_path = os.path.join(base_dir, task, RESULTS_DIRNAME)
        if not os.path.isdir(dir_path):
            continue
        for fname in sorted(os.listdir(dir_path)):
            if not fname.endswith(".jsonl"):
                continue
            info = parse_filename(fname, task)
            if info is None:
                continue
            if model_filter and model_filter.lower() not in info["model"].lower():
                continue
            rows = load_jsonl(os.path.join(dir_path, fname))
            metrics = compute_metrics(rows)
            if metrics is None:
                continue
            per_file.append((info, metrics))
            n_loaded += 1

    # Aggregate: for binary tasks each (task, model, fp, k, prompt) maps to 1 file.
    # For Tox21 each (task, model, fp, k, prompt) maps to up to 12 files (one per assay)
    # — we mean accuracy/F1 across them.
    grouped = defaultdict(list)  # key -> list of metrics dicts
    for info, metrics in per_file:
        key = (info["task"], info["model"], info["fp"], info["k"], info["prompt"])
        grouped[key].append(metrics)

    out = {}
    for key, metrics_list in grouped.items():
        if not metrics_list:
            continue
        accs = [m["accuracy"] for m in metrics_list]
        f1s = [m["macro_f1"] for m in metrics_list]
        parse_rates = [m["parse_rate"] for m in metrics_list]
        n_total = sum(m["n"] for m in metrics_list)
        out[key] = {
            "accuracy": sum(accs) / len(accs),
            "macro_f1": sum(f1s) / len(f1s),
            "parse_rate": sum(parse_rates) / len(parse_rates),
            "n": n_total,
            "n_files": len(metrics_list),
            "acc_std": statistics.stdev(accs) if len(accs) > 1 else 0.0,
        }
    return out, n_loaded


# =========================
# Markdown helpers
# =========================
def fmt_pct(x):
    if x is None:
        return "—"
    return f"{x * 100:.1f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def find_top(items, key_fn, threshold=0.0005):
    """Return list of items tied for the maximum value of key_fn(item)."""
    if not items:
        return []
    best = max(key_fn(it) for it in items)
    return [it for it in items if best - key_fn(it) <= threshold]


# =========================
# Table builders
# =========================
def table1_best_fp_per_task(results):
    """For each task, which fingerprint has highest mean accuracy across all
    (model, k, prompt) configurations?"""
    print("\n## Table 1 — Best fingerprint per task")
    print("\nMean accuracy across all (model, k, prompt) configurations for each fingerprint.\n")

    by_task = defaultdict(lambda: defaultdict(list))  # task -> fp -> [acc]
    for (task, model, fp, k, prompt), m in results.items():
        by_task[task][fp].append(m["accuracy"])

    rows = []
    for task in TASKS:
        if task not in by_task:
            continue
        fp_means = []
        for fp in FINGERPRINTS:
            accs = by_task[task].get(fp, [])
            if not accs:
                continue
            fp_means.append({"fp": fp, "mean_acc": sum(accs) / len(accs), "n": len(accs)})
        if not fp_means:
            continue
        winners = find_top(fp_means, lambda x: x["mean_acc"],
                           threshold=TIE_THRESHOLD_PCT / 100)
        winner_names = ", ".join(w["fp"] for w in winners)
        winner_acc = fmt_pct(winners[0]["mean_acc"])
        n_configs = winners[0]["n"]
        rows.append([task, winner_names, winner_acc, n_configs])
    print(md_table(["Task", "Best fingerprint(s)", "Mean acc %", "# configs averaged"], rows))


def table2_best_k_per_task(results):
    """For each task, which k value has highest mean accuracy across all
    (model, fp, prompt) configurations?"""
    print("\n## Table 2 — Best k (number of examples) per task")
    print("\nMean accuracy across all (model, fp, prompt) configurations for each k.\n")

    by_task = defaultdict(lambda: defaultdict(list))  # task -> k -> [acc]
    for (task, model, fp, k, prompt), m in results.items():
        by_task[task][k].append(m["accuracy"])

    rows = []
    for task in TASKS:
        if task not in by_task:
            continue
        k_means = []
        for k in sorted(by_task[task].keys()):
            accs = by_task[task][k]
            if not accs:
                continue
            k_means.append({"k": k, "mean_acc": sum(accs) / len(accs), "n": len(accs)})
        if not k_means:
            continue
        winners = find_top(k_means, lambda x: x["mean_acc"],
                           threshold=TIE_THRESHOLD_PCT / 100)
        winner_ks = ", ".join(f"k={w['k']}" for w in winners)
        winner_acc = fmt_pct(winners[0]["mean_acc"])

        # Per-k accuracy breakdown for context
        k_breakdown = ", ".join(
            f"k={km['k']}: {fmt_pct(km['mean_acc'])}" for km in sorted(k_means, key=lambda x: x["k"])
        )
        rows.append([task, winner_ks, winner_acc, k_breakdown])
    print(md_table(["Task", "Best k", "Mean acc %", "All k breakdown"], rows))


def table3_best_overall_per_task(results):
    """For each task, single best (model, fp, k, prompt) configuration."""
    print("\n## Table 3 — Best overall configuration per task")
    print("\nThe single (model, fingerprint, k, prompt) configuration with the highest accuracy.\n")

    by_task = defaultdict(list)
    for (task, model, fp, k, prompt), m in results.items():
        by_task[task].append({
            "model": model, "fp": fp, "k": k, "prompt": prompt,
            "acc": m["accuracy"], "f1": m["macro_f1"], "parse": m["parse_rate"],
        })

    rows = []
    for task in TASKS:
        if task not in by_task:
            continue
        winners = find_top(by_task[task], lambda x: x["acc"],
                           threshold=TIE_THRESHOLD_PCT / 100)
        for w in winners:
            rows.append([
                task, w["model"], w["fp"], f"k={w['k']}", w["prompt"],
                fmt_pct(w["acc"]), f"{w['f1']:.3f}", fmt_pct(w["parse"]),
            ])
    print(md_table(
        ["Task", "Model", "Fingerprint", "k", "Prompt", "Acc %", "Macro F1", "Parse %"],
        rows
    ))


def table4_best_per_task_model(results):
    """For each (task, model), best (fp, k, prompt) configuration."""
    print("\n## Table 4 — Best (fp, k, prompt) per (task, model)")
    print("\nFor each task and model, which retrieval configuration worked best.\n")

    by_tm = defaultdict(list)
    for (task, model, fp, k, prompt), m in results.items():
        by_tm[(task, model)].append({
            "fp": fp, "k": k, "prompt": prompt,
            "acc": m["accuracy"], "f1": m["macro_f1"], "parse": m["parse_rate"],
        })

    # Print one sub-table per task
    for task in TASKS:
        task_models = sorted({m for (t, m) in by_tm if t == task})
        if not task_models:
            continue
        print(f"\n### {task}\n")
        rows = []
        for model in task_models:
            configs = by_tm.get((task, model), [])
            if not configs:
                continue
            winners = find_top(configs, lambda x: x["acc"],
                               threshold=TIE_THRESHOLD_PCT / 100)
            for w in winners:
                rows.append([
                    model, w["fp"], f"k={w['k']}", w["prompt"],
                    fmt_pct(w["acc"]), f"{w['f1']:.3f}", fmt_pct(w["parse"]),
                ])
        print(md_table(
            ["Model", "Fingerprint", "k", "Prompt", "Acc %", "Macro F1", "Parse %"],
            rows
        ))


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE_DEFAULT,
                    help="Base path under which task folders live")
    ap.add_argument("--task", default=None,
                    help="Restrict to one task (BBBP, BACE, HIV, ClinTox, Tox21)")
    ap.add_argument("--model", default=None,
                    help="Restrict to models whose short name contains this substring")
    args = ap.parse_args()

    base = args.base
    if not os.path.isdir(base):
        raise SystemExit(f"Base directory not found: {base}")

    print(f"# Retrieval evaluation report\n")
    print(f"_Base directory: `{base}`_\n")
    print(f"_Unparseable predictions count as wrong._\n")
    print(f"_Ties shown within {TIE_THRESHOLD_PCT} percentage points._\n")

    results, n_loaded = collect_results(
        base, task_filter=args.task, model_filter=args.model
    )

    if n_loaded == 0:
        print(f"# No result files found under {base}")
        print(f"Looked in: {{task}}/{RESULTS_DIRNAME}/ for files matching:")
        print(f"  - Binary tasks: {{model}}_{{TASK}}_retrieval_{{fp}}_k{{k}}_{{prompt}}.jsonl")
        print(f"  - Tox21:        {{model}}_Tox21_{{assay}}_retrieval_{{fp}}_k{{k}}_{{prompt}}.jsonl")
        return

    print(f"_Loaded {n_loaded} result files; "
          f"{len(results)} unique (task, model, fp, k, prompt) configurations._\n")

    # Build all four tables
    table1_best_fp_per_task(results)
    table2_best_k_per_task(results)
    table3_best_overall_per_task(results)
    table4_best_per_task_model(results)


if __name__ == "__main__":
    main()