"""
compare_strategies.py

Compare two retrieval-strategy output files from run_ablation.py and find:
  - Where both got it right
  - Where both got it wrong
  - Where Morgan won and RDKit-weighted lost
  - Where RDKit-weighted won and Morgan lost  ← the interesting bucket

Usage:
    python compare_strategies.py                       # uses defaults below
    python compare_strategies.py <morgan_file> <weighted_file>
"""

import json
import sys
from pathlib import Path
from collections import defaultdict


# =========================
# Defaults — adjust paths to match your setup
# =========================
DEFAULT_RESULTS_DIR = "/home/jchan51/ChemLLM/ChemLLM_New/Silimarity/Results"
DEFAULT_MORGAN_FILE = "qwen3_4b_BBBP_smiles_retrieval_morgan_zero_shot.jsonl"
DEFAULT_WEIGHTED_FILE = "qwen3_4b_BBBP_smiles_retrieval_rdkit_desc_weighted_zero_shot.jsonl"


# =========================
# Loading + normalization
# =========================
def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_label(label):
    """Accept '0', '1', 0, 1, ' 1 ', etc. Returns 0, 1, or None."""
    if label is None:
        return None
    if isinstance(label, bool):
        return int(label)
    if isinstance(label, int):
        return label if label in (0, 1) else None
    if isinstance(label, str):
        cleaned = label.strip()
        if cleaned in ("0", "0.0"):
            return 0
        if cleaned in ("1", "1.0"):
            return 1
    return None


def index_by_id(rows):
    return {r["id"]: r for r in rows}


# =========================
# Retrieval-quality helpers
# =========================
def neighbor_label_agreement(row, true_label):
    """How many of the top-K retrieved neighbors have the same label as the true label?"""
    examples = row.get("retrieved_examples", [])
    if not examples:
        return 0, 0
    match = 0
    total = 0
    for ex in examples:
        nlabel = normalize_label(ex.get("label"))
        if nlabel is None:
            continue
        total += 1
        if nlabel == true_label:
            match += 1
    return match, total


def max_retrieval_similarity(row):
    examples = row.get("retrieved_examples", [])
    if not examples:
        return 0.0
    scores = [float(ex.get("score", 0.0)) for ex in examples]
    return max(scores) if scores else 0.0


def format_neighbors(row, max_show=3):
    examples = row.get("retrieved_examples", [])[:max_show]
    if not examples:
        return "    (no retrieval)"
    lines = []
    for i, ex in enumerate(examples, 1):
        smi = ex.get("smiles", "?")
        lab = ex.get("label", "?")
        score = float(ex.get("score", 0.0))
        # also show per-method scores if present, for context
        morgan_s = ex.get("morgan_score")
        desc_s = ex.get("desc_weighted_score")
        extras = []
        if morgan_s is not None:
            extras.append(f"morgan={float(morgan_s):.3f}")
        if desc_s is not None:
            extras.append(f"desc_w={float(desc_s):.3f}")
        extra_str = f"  ({', '.join(extras)})" if extras else ""
        lines.append(f"    {i}. label={lab}  sim={score:.4f}{extra_str}  {smi}")
    return "\n".join(lines)


# =========================
# Bucketing
# =========================
def bucket_predictions(morgan_idx, weighted_idx):
    """Group test IDs into 4 buckets based on which strategy got it right."""
    buckets = {
        "both_correct": [],
        "both_wrong": [],
        "morgan_only": [],     # morgan right, weighted wrong
        "weighted_only": [],   # weighted right, morgan wrong
        "unparseable": [],     # one or both predictions failed to parse
    }
    common_ids = sorted(set(morgan_idx) & set(weighted_idx))
    for tid in common_ids:
        m_row = morgan_idx[tid]
        w_row = weighted_idx[tid]
        true_label = normalize_label(m_row.get("true_label"))
        m_pred = normalize_label(m_row.get("predicted_label"))
        w_pred = normalize_label(w_row.get("predicted_label"))
        if true_label is None or m_pred is None or w_pred is None:
            buckets["unparseable"].append(tid)
            continue
        m_right = (m_pred == true_label)
        w_right = (w_pred == true_label)
        if m_right and w_right:
            buckets["both_correct"].append(tid)
        elif not m_right and not w_right:
            buckets["both_wrong"].append(tid)
        elif m_right and not w_right:
            buckets["morgan_only"].append(tid)
        else:
            buckets["weighted_only"].append(tid)
    return buckets


# =========================
# Reporting
# =========================
def print_summary(buckets, morgan_idx, weighted_idx):
    total = sum(len(v) for v in buckets.values())
    print("=" * 72)
    print("BUCKET BREAKDOWN")
    print("=" * 72)
    print(f"  Total compared:              {total}")
    print(f"  Both correct:                {len(buckets['both_correct']):>4}  "
          f"({100 * len(buckets['both_correct']) / total:.1f}%)")
    print(f"  Both wrong:                  {len(buckets['both_wrong']):>4}  "
          f"({100 * len(buckets['both_wrong']) / total:.1f}%)")
    print(f"  Morgan only correct:         {len(buckets['morgan_only']):>4}  "
          f"({100 * len(buckets['morgan_only']) / total:.1f}%)")
    print(f"  RDKit-weighted only correct: {len(buckets['weighted_only']):>4}  "
          f"({100 * len(buckets['weighted_only']) / total:.1f}%)")
    if buckets["unparseable"]:
        print(f"  Unparseable predictions:     {len(buckets['unparseable']):>4}")
    print()

    # Disagreement stats
    disagreement = len(buckets["morgan_only"]) + len(buckets["weighted_only"])
    print(f"  Total disagreements:         {disagreement}  "
          f"(strategies gave different predictions)")
    if disagreement > 0:
        win_rate = len(buckets["morgan_only"]) / disagreement * 100
        print(f"  Morgan wins {len(buckets['morgan_only'])}/{disagreement} "
              f"disagreements ({win_rate:.1f}%)")


def print_retrieval_quality_summary(buckets, morgan_idx, weighted_idx):
    print()
    print("=" * 72)
    print("RETRIEVAL QUALITY PER BUCKET (mean values)")
    print("=" * 72)
    print(f"{'Bucket':<32}{'Morgan max-sim':>16}{'Morgan agree':>16}{'Weighted max-sim':>20}{'Weighted agree':>18}")
    print("-" * 102)
    for bucket_name in ("both_correct", "both_wrong", "morgan_only", "weighted_only"):
        ids = buckets[bucket_name]
        if not ids:
            print(f"{bucket_name:<32}{'(empty)':>16}")
            continue
        m_sims = []
        m_agrees = []
        w_sims = []
        w_agrees = []
        for tid in ids:
            true_label = normalize_label(morgan_idx[tid].get("true_label"))
            m_sims.append(max_retrieval_similarity(morgan_idx[tid]))
            w_sims.append(max_retrieval_similarity(weighted_idx[tid]))
            m_match, m_total = neighbor_label_agreement(morgan_idx[tid], true_label)
            w_match, w_total = neighbor_label_agreement(weighted_idx[tid], true_label)
            m_agrees.append(m_match / m_total if m_total else 0.0)
            w_agrees.append(w_match / w_total if w_total else 0.0)
        print(f"{bucket_name:<32}"
              f"{sum(m_sims) / len(m_sims):>16.3f}"
              f"{sum(m_agrees) / len(m_agrees):>16.2%}"
              f"{sum(w_sims) / len(w_sims):>20.3f}"
              f"{sum(w_agrees) / len(w_agrees):>18.2%}")


def print_detailed_cases(ids, label_for_bucket, morgan_idx, weighted_idx, max_cases=None):
    if not ids:
        print(f"\n[No cases in bucket: {label_for_bucket}]")
        return
    print()
    print("=" * 72)
    print(f"DETAILED CASES: {label_for_bucket}")
    print("=" * 72)
    if max_cases is not None:
        ids = ids[:max_cases]
        print(f"Showing first {len(ids)} cases.\n")
    for tid in ids:
        m_row = morgan_idx[tid]
        w_row = weighted_idx[tid]
        true_label = normalize_label(m_row.get("true_label"))
        m_pred = normalize_label(m_row.get("predicted_label"))
        w_pred = normalize_label(w_row.get("predicted_label"))
        smi = m_row.get("smiles", "?")
        print("-" * 72)
        print(f"id={tid}  true_label={true_label}  SMILES={smi}")
        print()

        m_match, m_total = neighbor_label_agreement(m_row, true_label)
        w_match, w_total = neighbor_label_agreement(w_row, true_label)

        print(f"  [Morgan]  predicted={m_pred}  "
              f"{'CORRECT' if m_pred == true_label else 'WRONG'}  "
              f"neighbor_label_agreement={m_match}/{m_total}")
        print(format_neighbors(m_row))
        explanation = (m_row.get("explanation") or "").strip()
        if explanation:
            print(f"    Model explanation: {explanation[:200]}")
        print()

        print(f"  [RDKit-weighted]  predicted={w_pred}  "
              f"{'CORRECT' if w_pred == true_label else 'WRONG'}  "
              f"neighbor_label_agreement={w_match}/{w_total}")
        print(format_neighbors(w_row))
        explanation = (w_row.get("explanation") or "").strip()
        if explanation:
            print(f"    Model explanation: {explanation[:200]}")
        print()


# =========================
# Main
# =========================
def main():
    if len(sys.argv) == 3:
        morgan_path = sys.argv[1]
        weighted_path = sys.argv[2]
    else:
        morgan_path = str(Path(DEFAULT_RESULTS_DIR) / DEFAULT_MORGAN_FILE)
        weighted_path = str(Path(DEFAULT_RESULTS_DIR) / DEFAULT_WEIGHTED_FILE)

    print(f"Loading Morgan results:   {morgan_path}")
    print(f"Loading Weighted results: {weighted_path}")

    morgan_rows = load_jsonl(morgan_path)
    weighted_rows = load_jsonl(weighted_path)
    morgan_idx = index_by_id(morgan_rows)
    weighted_idx = index_by_id(weighted_rows)
    print(f"Loaded {len(morgan_idx)} Morgan rows, {len(weighted_idx)} Weighted rows")
    print()

    buckets = bucket_predictions(morgan_idx, weighted_idx)

    print_summary(buckets, morgan_idx, weighted_idx)
    print_retrieval_quality_summary(buckets, morgan_idx, weighted_idx)

    # The bucket you asked about: show all of them, no cap
    print_detailed_cases(
        buckets["weighted_only"],
        "RDKit-weighted ONLY CORRECT (where RDKit beats Morgan)",
        morgan_idx, weighted_idx,
        max_cases=None,
    )

    # For context, show the first few cases where Morgan beats Weighted
    print_detailed_cases(
        buckets["morgan_only"],
        "Morgan ONLY CORRECT (where Morgan beats RDKit) — first 5",
        morgan_idx, weighted_idx,
        max_cases=5,
    )


if __name__ == "__main__":
    main()