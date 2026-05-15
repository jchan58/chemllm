"""
evaluate_retro.py — Summarize retrosynthesis results across all conditions.

Walks {base}/*.jsonl (default ./results/) and computes 7 metrics per
(model, approach, fingerprint, k, prompt) configuration:

  - Exact Match (top-1)        ↑   canonicalized sorted reactant-set comparison
  - Validity                   ↑   fraction whose SMILES parses via RDKit
  - Invalid %                  ↓   1 - Validity (ChemLLMBench's reporting style)
  - MACCS FTS                  ↑   Tanimoto similarity on MACCS keys
  - RDK FTS                    ↑   Tanimoto similarity on RDKit (Daylight) FP
  - Morgan FTS                 ↑   Tanimoto similarity on Morgan r=2 (= ECFP4)
  - BLEU                       ↑   4-gram BLEU on the SMILES strings
  - Levenshtein                ↓   string edit distance, mean

Conventions:
  - Unparseable predictions count as wrong for Exact Match.
  - FTS metrics are averaged ONLY over valid predictions (invalid skipped).
    Validity column makes it clear how many were dropped.
  - BLEU and Levenshtein computed on raw output vs raw ground truth strings.
  - Ties shown within 0.05 percentage points.

Prints 5 Markdown tables:
  1. Accuracy + validity + FTS summary per (model, approach, prompt)
  2. Best fingerprint per (approach, k)
  3. Best k per (approach, fingerprint)
  4. Best overall configuration per model
  5. Approach comparison (mean acc/validity/FTS per approach)

Filename formats expected:
  smiles_only:        {model}_uspto50k_smiles_only_{prompt}.jsonl
  retrieval_product:  {model}_uspto50k_retrieval_product_{fp}_k{k}_{prompt}.jsonl
  retrieval_scaffold: {model}_uspto50k_retrieval_scaffold_{fp}_k{k}_{prompt}.jsonl
  retrieval_twopass:  {model}_uspto50k_retrieval_twopass_{fp}_k{k}_{prompt}.jsonl

Usage:
    python evaluate_retro.py
    python evaluate_retro.py --base ./results
    python evaluate_retro.py --model gpt_4o_mini
    python evaluate_retro.py --approach retrieval_product
"""

import argparse
import json
import math
import os
import re
import warnings
from collections import Counter, defaultdict

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


# =========================
# Config
# =========================
DATASET = "uspto50k"

FINGERPRINTS = ["maccs", "ecfp2", "ecfp4", "ecfp6", "fcfp4",
                "atompair", "torsion", "rdkit"]
FP_ALT = "|".join(sorted(FINGERPRINTS, key=len, reverse=True))

# Retrieval filename pattern (any of the three retrieval approaches)
RETRIEVAL_FILE_RE = re.compile(
    rf"^(?P<model>.+?)_{DATASET}_(?P<approach>retrieval_product|retrieval_scaffold|retrieval_twopass)"
    rf"_(?P<fp>{FP_ALT})_k(?P<k>\d+)_(?P<prompt>.+)\.jsonl$"
)

# Smiles_only filename pattern
SMILES_ONLY_FILE_RE = re.compile(
    rf"^(?P<model>.+?)_{DATASET}_smiles_only_(?P<prompt>.+)\.jsonl$"
)

TIE_THRESHOLD_PCT = 0.05


# =========================
# Per-prediction metric helpers
# =========================
def parse_combined_mol(smiles_string):
    """
    Parse a (possibly dot-separated) SMILES string as a single multi-component
    Mol. Returns the Mol or None if any component fails.
    """
    if not isinstance(smiles_string, str) or not smiles_string.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles_string.strip())
        return mol
    except Exception:
        return None


def fp_tanimoto(pred_mol, true_mol, fp_kind):
    """Compute Tanimoto similarity between predicted and true Mol on given fingerprint."""
    if pred_mol is None or true_mol is None:
        return None
    try:
        if fp_kind == "maccs":
            fp_p = MACCSkeys.GenMACCSKeys(pred_mol)
            fp_t = MACCSkeys.GenMACCSKeys(true_mol)
        elif fp_kind == "rdk":
            gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)
            fp_p = gen.GetFingerprint(pred_mol)
            fp_t = gen.GetFingerprint(true_mol)
        elif fp_kind == "morgan":
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            fp_p = gen.GetFingerprint(pred_mol)
            fp_t = gen.GetFingerprint(true_mol)
        else:
            return None
        return float(DataStructs.TanimotoSimilarity(fp_p, fp_t))
    except Exception:
        return None


def levenshtein(a, b):
    """Pure-Python Levenshtein distance. O(len(a) * len(b)) time, O(min) space."""
    if a is None:
        a = ""
    if b is None:
        b = ""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    previous_row = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        current_row = [i + 1]
        for j, cb in enumerate(b):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (ca != cb)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def _ngrams(seq, n):
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def bleu_score(pred, true, max_n=4, smoothing=1e-3):
    """
    Character-level corpus-style BLEU for one (pred, true) pair.
    Returns a value in [0, 1]. Uses geometric mean of n-gram precisions
    with weight 1/N on each, plus a brevity penalty.

    Smoothing: small epsilon added to precision so zero n-gram overlap
    doesn't give log(0).
    """
    if pred is None or true is None:
        return 0.0
    pred = str(pred)
    true = str(true)
    if not pred or not true:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        pred_ng = Counter(_ngrams(pred, n))
        true_ng = Counter(_ngrams(true, n))
        if not pred_ng:
            precisions.append(smoothing)
            continue
        overlap = sum(min(pred_ng[g], true_ng[g]) for g in pred_ng)
        total = sum(pred_ng.values())
        p = overlap / total if total > 0 else 0.0
        precisions.append(p if p > 0 else smoothing)

    log_avg = sum(math.log(p) for p in precisions) / len(precisions)
    geo_mean = math.exp(log_avg)

    # Brevity penalty
    if len(pred) >= len(true):
        bp = 1.0
    else:
        bp = math.exp(1 - len(true) / max(len(pred), 1))
    return bp * geo_mean


def canonical_reactant_set(reactants_string):
    """Sorted tuple of canonical SMILES, or None if any component invalid."""
    if not isinstance(reactants_string, str) or not reactants_string.strip():
        return None
    parts = [p.strip() for p in reactants_string.split(".") if p.strip()]
    if not parts:
        return None
    canon = []
    for p in parts:
        mol = Chem.MolFromSmiles(p)
        if mol is None:
            return None
        canon.append(Chem.MolToSmiles(mol))
    return tuple(sorted(canon))


def evaluate_row(row):
    """
    Compute all 7 metrics for one prediction. Returns dict with:
      exact_match (bool), valid (bool), maccs_fts/rdk_fts/morgan_fts (float or None),
      bleu (float), levenshtein (int)
    FTS values are None when prediction is invalid (caller decides what to do).
    """
    pred = row.get("predicted_reactants")
    true = row.get("true_reactants")

    # Some scripts already wrote exact_match / predicted_valid — trust them if present
    exact_match = row.get("exact_match")
    valid = row.get("predicted_valid")

    if exact_match is None or valid is None:
        true_canon = canonical_reactant_set(true)
        pred_canon = canonical_reactant_set(pred)
        exact_match = (pred_canon is not None and true_canon is not None
                       and pred_canon == true_canon)
        valid = pred_canon is not None

    # FTS metrics — need valid predicted Mol
    pred_mol = parse_combined_mol(pred) if valid else None
    true_mol = parse_combined_mol(true)
    maccs_fts = fp_tanimoto(pred_mol, true_mol, "maccs")
    rdk_fts = fp_tanimoto(pred_mol, true_mol, "rdk")
    morgan_fts = fp_tanimoto(pred_mol, true_mol, "morgan")

    # String metrics — always computable
    bleu = bleu_score(pred, true)
    lev = levenshtein(pred, true)

    return {
        "exact_match": bool(exact_match),
        "valid": bool(valid),
        "maccs_fts": maccs_fts,
        "rdk_fts": rdk_fts,
        "morgan_fts": morgan_fts,
        "bleu": bleu,
        "levenshtein": lev,
    }


# =========================
# File aggregation
# =========================
def compute_file_metrics(rows):
    """Aggregate metrics over all rows from one result file."""
    if not rows:
        return None
    n = len(rows)
    per_row = [evaluate_row(r) for r in rows]

    n_match = sum(1 for r in per_row if r["exact_match"])
    n_valid = sum(1 for r in per_row if r["valid"])

    # FTS averages — only over valid predictions
    valid_rows = [r for r in per_row if r["valid"]]
    if valid_rows:
        maccs_mean = sum(r["maccs_fts"] for r in valid_rows if r["maccs_fts"] is not None) \
            / max(1, sum(1 for r in valid_rows if r["maccs_fts"] is not None))
        rdk_mean = sum(r["rdk_fts"] for r in valid_rows if r["rdk_fts"] is not None) \
            / max(1, sum(1 for r in valid_rows if r["rdk_fts"] is not None))
        morgan_mean = sum(r["morgan_fts"] for r in valid_rows if r["morgan_fts"] is not None) \
            / max(1, sum(1 for r in valid_rows if r["morgan_fts"] is not None))
    else:
        maccs_mean = rdk_mean = morgan_mean = 0.0

    # BLEU and Levenshtein — over all rows (string metrics work on raw text)
    bleu_mean = sum(r["bleu"] for r in per_row) / n
    lev_mean = sum(r["levenshtein"] for r in per_row) / n

    return {
        "n": n,
        "accuracy": n_match / n,
        "validity": n_valid / n,
        "invalid": (n - n_valid) / n,
        "maccs_fts": maccs_mean,
        "rdk_fts": rdk_mean,
        "morgan_fts": morgan_mean,
        "bleu": bleu_mean,
        "levenshtein": lev_mean,
    }


# =========================
# Discovery
# =========================
def parse_filename(fname):
    m = RETRIEVAL_FILE_RE.match(fname)
    if m:
        info = m.groupdict()
        info["k"] = int(info["k"])
        return info
    m = SMILES_ONLY_FILE_RE.match(fname)
    if m:
        info = m.groupdict()
        info["approach"] = "smiles_only"
        info["fp"] = None
        info["k"] = 0
        return info
    return None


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


def collect_results(base_dir, model_filter=None, approach_filter=None,
                    fp_filter=None, k_filter=None):
    """
    Recursively walk base_dir and any subdirectories; return dict keyed by
    (model, approach, fp, k, prompt) -> metrics.

    Skips files inside 'pass1_cache' subdirectories — those are Pass 1
    intermediate caches, not final results.
    """
    results = {}
    n_loaded = 0
    if not os.path.isdir(base_dir):
        return results, n_loaded
    for dirpath, dirnames, filenames in os.walk(base_dir):
        # Skip pass1_cache subtrees
        if "pass1_cache" in dirpath.split(os.sep):
            continue
        for fname in sorted(filenames):
            if not fname.endswith(".jsonl"):
                continue
            info = parse_filename(fname)
            if info is None:
                continue
            if model_filter and model_filter.lower() not in info["model"].lower():
                continue
            if approach_filter and approach_filter != info["approach"]:
                continue
            if fp_filter and info["fp"] != fp_filter:
                continue
            if k_filter is not None and info["k"] != k_filter:
                continue
            rows = load_jsonl(os.path.join(dirpath, fname))
            metrics = compute_file_metrics(rows)
            if metrics is None:
                continue
            key = (info["model"], info["approach"], info["fp"], info["k"], info["prompt"])
            results[key] = metrics
            n_loaded += 1
    return results, n_loaded


# =========================
# Markdown helpers
# =========================
def fmt_pct(x):
    if x is None:
        return "—"
    return f"{x * 100:.1f}"


def fmt_fts(x):
    if x is None:
        return "—"
    return f"{x:.3f}"


def fmt_int(x):
    if x is None:
        return "—"
    return f"{x:.1f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def find_top(items, key_fn, threshold=0.0005, descending=True):
    if not items:
        return []
    if descending:
        best = max(key_fn(it) for it in items)
        return [it for it in items if best - key_fn(it) <= threshold]
    best = min(key_fn(it) for it in items)
    return [it for it in items if key_fn(it) - best <= threshold]


# =========================
# Tables
# =========================
def table1_per_model_condition(results):
    """One row per (model, approach, prompt) — best config in that bucket, all 7 metrics."""
    print("\n## Table 1 — Full metrics per (model, approach, prompt)\n")
    print("For each (model, approach, prompt), shows the best (fp, k) by exact-match accuracy.\n")

    buckets = defaultdict(list)
    for (model, approach, fp, k, prompt), m in results.items():
        buckets[(model, approach, prompt)].append((fp, k, m))

    rows = []
    for (model, approach, prompt) in sorted(buckets.keys()):
        configs = buckets[(model, approach, prompt)]
        winners = find_top(configs, lambda x: x[2]["accuracy"],
                           threshold=TIE_THRESHOLD_PCT / 100)
        for fp, k, m in winners:
            fp_disp = fp if fp else "—"
            k_disp = f"k={k}" if k > 0 else "—"
            rows.append([
                model, approach, prompt, fp_disp, k_disp,
                fmt_pct(m["accuracy"]),
                fmt_pct(m["validity"]),
                fmt_pct(m["invalid"]),
                fmt_fts(m["maccs_fts"]),
                fmt_fts(m["rdk_fts"]),
                fmt_fts(m["morgan_fts"]),
                fmt_fts(m["bleu"]),
                fmt_int(m["levenshtein"]),
            ])
    print(md_table(
        ["Model", "Approach", "Prompt", "Best FP", "Best k",
         "Acc %", "Valid %", "Invalid %",
         "MACCS FTS", "RDK FTS", "Morgan FTS",
         "BLEU", "Lev ↓"],
        rows,
    ))


def table2_best_fp_per_approach_k(results):
    """For each (approach, k), which fp wins on average?"""
    print("\n## Table 2 — Best fingerprint per (approach, k)\n")
    print("Mean accuracy across all (model, prompt) configurations for each fingerprint.\n")

    buckets = defaultdict(lambda: defaultdict(list))
    for (model, approach, fp, k, prompt), m in results.items():
        if fp is None:
            continue
        buckets[(approach, k)][fp].append(m)

    rows = []
    for (approach, k) in sorted(buckets.keys()):
        fp_summary = []
        for fp in FINGERPRINTS:
            metrics_list = buckets[(approach, k)].get(fp, [])
            if not metrics_list:
                continue
            mean_acc = sum(x["accuracy"] for x in metrics_list) / len(metrics_list)
            mean_morgan = sum(x["morgan_fts"] for x in metrics_list) / len(metrics_list)
            fp_summary.append({
                "fp": fp, "mean_acc": mean_acc, "mean_morgan": mean_morgan,
                "n": len(metrics_list),
            })
        if not fp_summary:
            continue
        winners = find_top(fp_summary, lambda x: x["mean_acc"],
                           threshold=TIE_THRESHOLD_PCT / 100)
        winner_names = ", ".join(w["fp"] for w in winners)
        rows.append([
            approach, f"k={k}", winner_names,
            fmt_pct(winners[0]["mean_acc"]),
            fmt_fts(winners[0]["mean_morgan"]),
            winners[0]["n"],
        ])
    print(md_table(
        ["Approach", "k", "Best fingerprint(s)", "Mean acc %", "Mean Morgan FTS", "# configs"],
        rows,
    ))


def table3_best_k_per_approach_fp(results):
    """For each (approach, fp), which k wins, and full k=1/3/5 breakdown."""
    print("\n## Table 3 — Best k per (approach, fingerprint)\n")
    print("Mean accuracy across (model, prompt) for each k.\n")

    buckets = defaultdict(lambda: defaultdict(list))
    for (model, approach, fp, k, prompt), m in results.items():
        if fp is None:
            continue
        buckets[(approach, fp)][k].append(m)

    rows = []
    for (approach, fp) in sorted(buckets.keys()):
        k_summary = []
        for k in sorted(buckets[(approach, fp)].keys()):
            metrics_list = buckets[(approach, fp)][k]
            mean_acc = sum(x["accuracy"] for x in metrics_list) / len(metrics_list)
            k_summary.append({"k": k, "mean_acc": mean_acc})
        if not k_summary:
            continue
        winners = find_top(k_summary, lambda x: x["mean_acc"],
                           threshold=TIE_THRESHOLD_PCT / 100)
        winner_ks = ", ".join(f"k={w['k']}" for w in winners)
        breakdown = ", ".join(
            f"k={km['k']}: {fmt_pct(km['mean_acc'])}"
            for km in sorted(k_summary, key=lambda x: x["k"])
        )
        rows.append([approach, fp, winner_ks, breakdown])
    print(md_table(
        ["Approach", "Fingerprint", "Best k", "k breakdown (mean acc %)"],
        rows,
    ))


def table4_best_per_model(results):
    """For each model, single best (approach, fp, k, prompt) by exact match accuracy."""
    print("\n## Table 4 — Best overall configuration per model\n")
    print("The single highest-accuracy configuration for each model across all approaches.\n")

    by_model = defaultdict(list)
    for (model, approach, fp, k, prompt), m in results.items():
        by_model[model].append({
            "approach": approach, "fp": fp, "k": k, "prompt": prompt,
            "metrics": m,
        })

    rows = []
    for model in sorted(by_model.keys()):
        winners = find_top(by_model[model], lambda x: x["metrics"]["accuracy"],
                           threshold=TIE_THRESHOLD_PCT / 100)
        for w in winners:
            m = w["metrics"]
            fp_disp = w["fp"] if w["fp"] else "—"
            k_disp = f"k={w['k']}" if w["k"] > 0 else "—"
            rows.append([
                model, w["approach"], fp_disp, k_disp, w["prompt"],
                fmt_pct(m["accuracy"]),
                fmt_pct(m["validity"]),
                fmt_fts(m["maccs_fts"]),
                fmt_fts(m["morgan_fts"]),
                fmt_fts(m["bleu"]),
                fmt_int(m["levenshtein"]),
            ])
    print(md_table(
        ["Model", "Approach", "FP", "k", "Prompt",
         "Acc %", "Valid %",
         "MACCS FTS", "Morgan FTS", "BLEU", "Lev ↓"],
        rows,
    ))


def table5_approach_comparison(results):
    """Mean and best per approach — answers 'which approach wins overall?'"""
    print("\n## Table 5 — Approach comparison\n")
    print("Aggregated metrics per approach. Mean is across all configs in that approach.\n")

    by_approach = defaultdict(list)
    for (model, approach, fp, k, prompt), m in results.items():
        by_approach[approach].append(m)

    order = ["smiles_only", "retrieval_product", "retrieval_scaffold", "retrieval_twopass"]
    rows = []
    for approach in order:
        configs = by_approach.get(approach, [])
        if not configs:
            continue
        mean_acc = sum(c["accuracy"] for c in configs) / len(configs)
        best_acc = max(c["accuracy"] for c in configs)
        mean_validity = sum(c["validity"] for c in configs) / len(configs)
        mean_maccs = sum(c["maccs_fts"] for c in configs) / len(configs)
        mean_morgan = sum(c["morgan_fts"] for c in configs) / len(configs)
        mean_bleu = sum(c["bleu"] for c in configs) / len(configs)
        mean_lev = sum(c["levenshtein"] for c in configs) / len(configs)
        rows.append([
            approach,
            len(configs),
            fmt_pct(mean_acc), fmt_pct(best_acc),
            fmt_pct(mean_validity),
            fmt_fts(mean_maccs), fmt_fts(mean_morgan),
            fmt_fts(mean_bleu), fmt_int(mean_lev),
        ])
    print(md_table(
        ["Approach", "# configs", "Mean Acc %", "Best Acc %", "Mean Valid %",
         "Mean MACCS", "Mean Morgan", "Mean BLEU", "Mean Lev ↓"],
        rows,
    ))


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="./results",
                    help="Directory containing JSONL result files")
    ap.add_argument("--model", default=None, help="Substring match on model name")
    ap.add_argument("--approach", default=None,
                    choices=["smiles_only", "retrieval_product",
                             "retrieval_scaffold", "retrieval_twopass"],
                    help="Filter to one approach")
    ap.add_argument("--fingerprint", default=None,
                    help="Filter to one fingerprint (maccs, ecfp4, etc.)")
    ap.add_argument("--k", type=int, default=None, help="Filter to one k value")
    args = ap.parse_args()

    base = args.base
    if not os.path.isdir(base):
        raise SystemExit(f"Directory not found: {base}")

    print(f"# Retrosynthesis evaluation report\n")
    print(f"_Base directory: `{base}`_\n")
    print(f"_Unparseable predictions count as wrong for exact match._  ")
    print(f"_FTS metrics averaged only over valid predictions; validity column "
          f"shows the drop rate._  ")
    print(f"_Ties shown within {TIE_THRESHOLD_PCT} percentage points._\n")

    results, n_loaded = collect_results(
        base, model_filter=args.model, approach_filter=args.approach,
        fp_filter=args.fingerprint, k_filter=args.k,
    )

    if n_loaded == 0:
        print(f"# No result files found under {base}")
        print(f"Looked for:")
        print(f"  - {{model}}_{DATASET}_smiles_only_{{prompt}}.jsonl")
        print(f"  - {{model}}_{DATASET}_retrieval_{{product|scaffold|twopass}}"
              f"_{{fp}}_k{{k}}_{{prompt}}.jsonl")
        return

    print(f"_Loaded {n_loaded} result files; "
          f"{len(results)} unique (model, approach, fp, k, prompt) configs._\n")

    table1_per_model_condition(results)
    table2_best_fp_per_approach_k(results)
    table3_best_k_per_approach_fp(results)
    table4_best_per_model(results)
    table5_approach_comparison(results)


if __name__ == "__main__":
    main()