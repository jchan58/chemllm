"""
evaluate_by_prompt.py — Print Markdown tables comparing models, conditions, tasks,
and prompt types.

This revised evaluator fixes the duplicate-row issue by keeping `prompt_type`
(e.g., zero_shot vs cot) as a first-class grouping variable.

It walks the property_prediction/ tree and reads every *.jsonl produced by the
smiles.py / smiles_synonyms.py / smiles_rdkit.py inference scripts.

Expected folder layout:
    BBBP/smiles_results/   ← smiles_only
    BBBP/syns_results/     ← smiles_synonyms
    BBBP/rdkit_results/    ← smiles_rdkit

Expected filenames:
    Binary tasks:
        {model_short}_{DATASET}_{condition}_{prompt_type}.jsonl

    Tox21:
        {model_short}_Tox21_{assay_slug}_{condition}_{prompt_type}.jsonl

Examples:
    gpt_4o_mini_BBBP_smiles_only_zero_shot.jsonl
    gpt_4o_mini_BBBP_smiles_rdkit_cot.jsonl
    gpt_4o_mini_Tox21_NR_AR_smiles_only_zero_shot.jsonl

Metric conventions:
- Unparseable predictions (predicted_label == None) are counted as wrong.
- Parse rate is reported separately.
- Accuracy and macro F1 are the main metrics.
- Reports are split by prompt type, so zero-shot and CoT are not mixed.

Usage:
    python evaluate_by_prompt.py
    python evaluate_by_prompt.py --base /path/to/property_prediction
    python evaluate_by_prompt.py --task BBBP
    python evaluate_by_prompt.py --model llama
    python evaluate_by_prompt.py --prompt zero_shot
    python evaluate_by_prompt.py --prompt cot
"""

import argparse
import json
import os
import re
from collections import defaultdict


BASE_DEFAULT = "/home/jchan51/ChemLLM/GPM/Baseline_1/property_prediction"

CONDITION_DIRS = {
    "smiles_only": "smiles_results",
    "smiles_synonyms": "syns_results",
    "smiles_rdkit": "rdkit_results",
}

CONDITIONS = ["smiles_only", "smiles_synonyms", "smiles_rdkit"]

TASKS = ["BBBP", "BACE", "HIV", "ClinTox", "Tox21"]

TOX21_ASSAYS = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53",
]


# =========================
# Metric computation
# =========================
def normalize_label(x):
    """Map a label-ish value to '1' / '0' / None."""
    if x is None:
        return None

    s = str(x).strip().lower()

    if s in {"1", "1.0", "yes", "y", "true", "positive", "active"}:
        return "1"

    if s in {"0", "0.0", "no", "n", "false", "negative", "inactive"}:
        return "0"

    return None


def compute_metrics(rows):
    """
    Compute accuracy, macro F1, per-class precision/recall, confusion matrix,
    and parse rate. Unparseable predictions count as wrong.
    """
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

    def per_class(cls):
        other = "1" if cls == "0" else "0"

        tp = cm[(cls, cls)]
        fn = cm[(cls, other)] + cm[(cls, "?")]
        fp = cm[(other, cls)]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        return precision, recall, f1

    p1, r1, f1_pos = per_class("1")
    p0, r0, f1_neg = per_class("0")

    macro_f1 = (f1_pos + f1_neg) / 2
    parse_rate = n_parsed / n_scored

    n_pos = cm[("1", "1")] + cm[("1", "0")] + cm[("1", "?")]
    n_neg = cm[("0", "0")] + cm[("0", "1")] + cm[("0", "?")]

    pred_pos = cm[("1", "1")] + cm[("0", "1")]
    pred_neg = cm[("0", "0")] + cm[("1", "0")]
    pred_unknown = cm[("1", "?")] + cm[("0", "?")]

    return {
        "n": n_scored,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "f1_pos": f1_pos,
        "f1_neg": f1_neg,
        "precision_pos": p1,
        "recall_pos": r1,
        "precision_neg": p0,
        "recall_neg": r0,
        "parse_rate": parse_rate,
        "n_unparsed": n_unparsed,
        "pred_pos_rate": pred_pos / n_scored,
        "pred_neg_rate": pred_neg / n_scored,
        "pred_unknown_rate": pred_unknown / n_scored,
        "cm": {
            "tp": cm[("1", "1")],
            "fn_parsed": cm[("1", "0")],
            "fn_unparsed": cm[("1", "?")],
            "tn": cm[("0", "0")],
            "fp_parsed": cm[("0", "1")],
            "fp_unparsed": cm[("0", "?")],
        },
    }


# =========================
# File discovery / parsing
# =========================
COND_ALT = "|".join(sorted(CONDITION_DIRS.keys(), key=len, reverse=True))

BINARY_FILE_RE = re.compile(
    rf"^(?P<model>.+?)_(?P<dataset>BBBP|BACE|HIV|ClinTox)_(?P<condition>{COND_ALT})_(?P<prompt>.+)\.jsonl$"
)

TOX21_FILE_RE = re.compile(
    rf"^(?P<model>.+?)_Tox21_(?P<assay>[A-Za-z0-9_]+)_(?P<condition>{COND_ALT})_(?P<prompt>.+)\.jsonl$"
)


def canonical_prompt(prompt):
    """Normalize prompt names so zero-shot variants group cleanly."""
    if prompt is None:
        return "unknown"

    p = str(prompt).strip()

    aliases = {
        "zero-shot": "zero_shot",
        "zeroshot": "zero_shot",
        "zero": "zero_shot",
        "zs": "zero_shot",
        "chain_of_thought": "cot",
        "chain-of-thought": "cot",
        "CoT": "cot",
    }

    return aliases.get(p, p)


def assay_slug_to_name(slug):
    """
    Convert filename assay slugs back to Tox21 assay names.

    Handles:
      NR_AR -> NR-AR
      NR_AR_LBD -> NR-AR-LBD
      NR_PPAR_gamma -> NR-PPAR-gamma
    """
    name = slug.replace("_", "-")

    for assay in TOX21_ASSAYS:
        if assay.lower() == name.lower():
            return assay

    return name


def parse_filename(fname, task):
    if task == "Tox21":
        m = TOX21_FILE_RE.match(fname)

        if not m:
            return None

        info = m.groupdict()
        info["task"] = "Tox21"
        info["assay"] = assay_slug_to_name(info["assay"])
        info["prompt"] = canonical_prompt(info["prompt"])

        return info

    m = BINARY_FILE_RE.match(fname)

    if not m:
        return None

    info = m.groupdict()
    info["task"] = info["dataset"]
    info["assay"] = None
    info["prompt"] = canonical_prompt(info["prompt"])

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


def discover_results(base_dir, task_filter=None, model_filter=None, prompt_filter=None):
    """
    Walk base_dir/{task}/{condition_dir}/*.jsonl and yield dicts with keys:
        task, model, condition, prompt, assay, path
    """
    for task in TASKS:
        if task_filter and task != task_filter:
            continue

        for condition, folder in CONDITION_DIRS.items():
            dir_path = os.path.join(base_dir, task, folder)

            if not os.path.isdir(dir_path):
                continue

            for fname in sorted(os.listdir(dir_path)):
                if not fname.endswith(".jsonl"):
                    continue

                info = parse_filename(fname, task)

                if info is None:
                    continue

                if info["condition"] != condition:
                    continue

                if model_filter and model_filter.lower() not in info["model"].lower():
                    continue

                if prompt_filter and canonical_prompt(prompt_filter) != info["prompt"]:
                    continue

                info["path"] = os.path.join(dir_path, fname)

                yield info


# =========================
# Markdown helpers
# =========================
def fmt_pct(x):
    if x is None:
        return "—"

    return f"{x * 100:.1f}"


def fmt_float(x, digits=3):
    if x is None:
        return "—"

    return f"{x:.{digits}f}"


def fmt_delta(x):
    if x is None:
        return "—"

    return f"{x * 100:+.1f}"


def mean(vals):
    vals = [v for v in vals if v is not None]

    if not vals:
        return None

    return sum(vals) / len(vals)


def sample_std(vals):
    vals = [v for v in vals if v is not None]

    if len(vals) <= 1:
        return None

    m = mean(vals)

    return (sum((x - m) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join(["---"] * len(headers)) + "|")

    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")

    return "\n".join(out)


# =========================
# Index helpers
# =========================
def get_prompt_order(prompts):
    preferred = ["zero_shot", "cot"]
    ordered = [p for p in preferred if p in prompts]
    ordered.extend(sorted(p for p in prompts if p not in preferred))
    return ordered


def build_metric_index(results):
    """
    idx[(model, condition, prompt, assay)] = metrics
    """
    idx = {}

    for r in results:
        key = (
            r["model"],
            r["condition"],
            r["prompt"],
            r.get("assay"),
        )
        idx[key] = r["metrics"]

    return idx


# =========================
# Binary task reports
# =========================
def report_binary_prompt_section(results, prompt):
    prompt_results = [r for r in results if r["prompt"] == prompt]

    if not prompt_results:
        return

    print(f"\n### Prompt: `{prompt}`\n")

    models = sorted({r["model"] for r in prompt_results})
    idx = build_metric_index(prompt_results)

    print("#### Accuracy (%) by model × condition\n")

    headers = ["Model"] + CONDITIONS + ["Δ syn vs smiles", "Δ rdkit vs smiles"]
    rows = []

    for model in models:
        cells = [model]
        accs = {}

        for condition in CONDITIONS:
            m = idx.get((model, condition, prompt, None))
            accs[condition] = m["accuracy"] if m else None
            cells.append(fmt_pct(accs[condition]))

        if accs["smiles_only"] is not None and accs["smiles_synonyms"] is not None:
            cells.append(fmt_delta(accs["smiles_synonyms"] - accs["smiles_only"]))
        else:
            cells.append("—")

        if accs["smiles_only"] is not None and accs["smiles_rdkit"] is not None:
            cells.append(fmt_delta(accs["smiles_rdkit"] - accs["smiles_only"]))
        else:
            cells.append("—")

        rows.append(cells)

    print(md_table(headers, rows))

    print("\n#### Macro F1 by model × condition\n")

    headers = ["Model"] + CONDITIONS
    rows = []

    for model in models:
        cells = [model]

        for condition in CONDITIONS:
            m = idx.get((model, condition, prompt, None))
            cells.append(fmt_float(m["macro_f1"]) if m else "—")

        rows.append(cells)

    print(md_table(headers, rows))

    for condition in CONDITIONS:
        cond_rows = [
            r for r in prompt_results
            if r["condition"] == condition
        ]

        if not cond_rows:
            continue

        print(f"\n#### Detail — `{condition}` / `{prompt}`\n")

        headers = [
            "Model",
            "n",
            "Acc %",
            "Macro F1",
            "Parse %",
            "Pred pos %",
            "P(pos)",
            "R(pos)",
            "P(neg)",
            "R(neg)",
            "TP/FN/FP/TN",
        ]

        rows = []

        for r in sorted(cond_rows, key=lambda x: x["model"]):
            m = r["metrics"]
            cm = m["cm"]

            rows.append([
                r["model"],
                m["n"],
                fmt_pct(m["accuracy"]),
                f"{m['macro_f1']:.3f}",
                fmt_pct(m["parse_rate"]),
                fmt_pct(m["pred_pos_rate"]),
                f"{m['precision_pos']:.2f}",
                f"{m['recall_pos']:.2f}",
                f"{m['precision_neg']:.2f}",
                f"{m['recall_neg']:.2f}",
                f"{cm['tp']}/{cm['fn_parsed'] + cm['fn_unparsed']}/{cm['fp_parsed'] + cm['fp_unparsed']}/{cm['tn']}",
            ])

        print(md_table(headers, rows))


def report_binary_prompt_delta(results):
    """
    Compare CoT against zero_shot within each model and condition.
    """
    prompts = {r["prompt"] for r in results}

    if "zero_shot" not in prompts or "cot" not in prompts:
        return

    print("\n### CoT vs zero-shot delta\n")

    idx = build_metric_index(results)
    models = sorted({r["model"] for r in results})

    headers = [
        "Model",
        "Condition",
        "Δ Acc cot-zero",
        "Δ F1 cot-zero",
        "zero Acc",
        "cot Acc",
        "zero F1",
        "cot F1",
    ]

    rows = []

    for model in models:
        for condition in CONDITIONS:
            zero = idx.get((model, condition, "zero_shot", None))
            cot = idx.get((model, condition, "cot", None))

            if zero is None or cot is None:
                continue

            rows.append([
                model,
                condition,
                fmt_delta(cot["accuracy"] - zero["accuracy"]),
                f"{cot['macro_f1'] - zero['macro_f1']:+.3f}",
                fmt_pct(zero["accuracy"]),
                fmt_pct(cot["accuracy"]),
                f"{zero['macro_f1']:.3f}",
                f"{cot['macro_f1']:.3f}",
            ])

    if rows:
        print(md_table(headers, rows))
    else:
        print("_No matched zero_shot/cot pairs found._")


def report_binary_task(task, results):
    print(f"\n## {task}\n")

    if not results:
        print(f"_No results found for {task}._")
        return

    prompts = get_prompt_order({r["prompt"] for r in results})

    print(
        f"_Loaded prompts: {', '.join(f'`{p}`' for p in prompts)}. "
        "Metrics below are split by prompt type so zero-shot and CoT are not mixed._\n"
    )

    for prompt in prompts:
        report_binary_prompt_section(results, prompt)

    report_binary_prompt_delta(results)


# =========================
# Tox21 reports
# =========================
def report_tox21_prompt_section(results, prompt):
    prompt_results = [r for r in results if r["prompt"] == prompt]

    if not prompt_results:
        return

    print(f"\n### Prompt: `{prompt}`\n")
    print("#### Aggregated across assays (mean ± std)\n")

    by_model_cond = defaultdict(list)

    for r in prompt_results:
        by_model_cond[(r["model"], r["condition"])].append(r["metrics"])

    models = sorted({r["model"] for r in prompt_results})

    headers = ["Model"]
    headers.extend([f"{c} acc%" for c in CONDITIONS])
    headers.extend([f"{c} F1" for c in CONDITIONS])

    rows = []

    for model in models:
        cells = [model]

        for condition in CONDITIONS:
            ms = by_model_cond.get((model, condition), [])

            if not ms:
                cells.append("—")
                continue

            accs = [x["accuracy"] for x in ms]
            avg_acc = mean(accs)
            std_acc = sample_std(accs)

            if std_acc is None:
                cells.append(f"{avg_acc * 100:.1f}")
            else:
                cells.append(f"{avg_acc * 100:.1f} ± {std_acc * 100:.1f}")

        for condition in CONDITIONS:
            ms = by_model_cond.get((model, condition), [])

            if not ms:
                cells.append("—")
                continue

            f1s = [x["macro_f1"] for x in ms]
            cells.append(f"{mean(f1s):.3f}")

        rows.append(cells)

    print(md_table(headers, rows))

    print("\n#### Per-assay accuracy (%)\n")

    assays = sorted(
        {r["assay"] for r in prompt_results},
        key=lambda a: TOX21_ASSAYS.index(a) if a in TOX21_ASSAYS else 99,
    )

    by_mca = {}

    for r in prompt_results:
        by_mca[(r["model"], r["condition"], r["assay"])] = r["metrics"]

    headers = ["Model", "Condition"] + assays
    rows = []

    for model in models:
        for condition in CONDITIONS:
            has_any = any((model, condition, assay) in by_mca for assay in assays)

            if not has_any:
                continue

            cells = [model, condition]

            for assay in assays:
                mt = by_mca.get((model, condition, assay))
                cells.append(fmt_pct(mt["accuracy"]) if mt else "—")

            rows.append(cells)

    print(md_table(headers, rows))


def report_tox21_prompt_delta(results):
    prompts = {r["prompt"] for r in results}

    if "zero_shot" not in prompts or "cot" not in prompts:
        return

    print("\n### CoT vs zero-shot delta, aggregated across assays\n")

    by_model_cond_prompt = defaultdict(list)

    for r in results:
        by_model_cond_prompt[(r["model"], r["condition"], r["prompt"])].append(r["metrics"])

    models = sorted({r["model"] for r in results})

    headers = [
        "Model",
        "Condition",
        "Δ Acc cot-zero",
        "Δ F1 cot-zero",
        "zero Acc",
        "cot Acc",
        "zero F1",
        "cot F1",
    ]

    rows = []

    for model in models:
        for condition in CONDITIONS:
            zero_ms = by_model_cond_prompt.get((model, condition, "zero_shot"), [])
            cot_ms = by_model_cond_prompt.get((model, condition, "cot"), [])

            if not zero_ms or not cot_ms:
                continue

            zero_acc = mean([m["accuracy"] for m in zero_ms])
            cot_acc = mean([m["accuracy"] for m in cot_ms])
            zero_f1 = mean([m["macro_f1"] for m in zero_ms])
            cot_f1 = mean([m["macro_f1"] for m in cot_ms])

            rows.append([
                model,
                condition,
                fmt_delta(cot_acc - zero_acc),
                f"{cot_f1 - zero_f1:+.3f}",
                fmt_pct(zero_acc),
                fmt_pct(cot_acc),
                f"{zero_f1:.3f}",
                f"{cot_f1:.3f}",
            ])

    if rows:
        print(md_table(headers, rows))
    else:
        print("_No matched zero_shot/cot pairs found._")


def report_tox21(results):
    print("\n## Tox21\n")

    if not results:
        print("_No results found for Tox21._")
        return

    prompts = get_prompt_order({r["prompt"] for r in results})

    print(
        f"_Loaded prompts: {', '.join(f'`{p}`' for p in prompts)}. "
        "Metrics below are split by prompt type so zero-shot and CoT are not mixed._\n"
    )

    for prompt in prompts:
        report_tox21_prompt_section(results, prompt)

    report_tox21_prompt_delta(results)


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--base",
        default=BASE_DEFAULT,
        help="Base path under which task folders live",
    )

    ap.add_argument(
        "--task",
        default=None,
        help="Restrict to one task: BBBP, BACE, HIV, ClinTox, Tox21",
    )

    ap.add_argument(
        "--model",
        default=None,
        help="Restrict to models whose short name contains this substring",
    )

    ap.add_argument(
        "--prompt",
        default=None,
        help="Restrict to one prompt type, e.g. zero_shot or cot",
    )

    args = ap.parse_args()

    base = args.base

    if not os.path.isdir(base):
        raise SystemExit(f"Base directory not found: {base}")

    results_by_task = defaultdict(list)
    n_files = 0

    for info in discover_results(
        base,
        task_filter=args.task,
        model_filter=args.model,
        prompt_filter=args.prompt,
    ):
        rows = load_jsonl(info["path"])
        metrics = compute_metrics(rows)

        if metrics is None:
            continue

        results_by_task[info["task"]].append({
            "model": info["model"],
            "condition": info["condition"],
            "prompt": info["prompt"],
            "assay": info["assay"],
            "path": info["path"],
            "metrics": metrics,
        })

        n_files += 1

    if n_files == 0:
        print(f"# No result files found under {base}")
        print("Looked for *.jsonl in these subdirectories per task:")

        for cond, folder in CONDITION_DIRS.items():
            print(f"  - {{task}}/{folder}/   ({cond})")

        return

    print("# Evaluation report\n")
    print(f"_Base directory: `{base}` — {n_files} result files loaded._\n")
    print("_Unparseable predictions count as wrong. Parse rate reported separately._\n")
    print("_Results are grouped by prompt type (`zero_shot`, `cot`, etc.)._\n")

    for task in TASKS:
        if args.task and task != args.task:
            continue

        results = results_by_task.get(task, [])

        if not results:
            continue

        if task == "Tox21":
            report_tox21(results)
        else:
            report_binary_task(task, results)


if __name__ == "__main__":
    main()
