"""
retrieval_forward.py — Self-contained retrosynthesis pipeline.

Updates in this version:
  - Loads the training pool directly from the DataFrame in uspto_50.pickle
    (columns: reactants_mol, products_mol, reaction_type, set), bypassing
    `load_train_pool` from _retro_core which was discarding atom maps and
    class labels.
  - Parses reaction_type strings like '<RX_1>' into integers 1-10.
  - Keeps BOTH a mapped and unmapped SMILES per training reaction. Mapped
    versions feed RDChiral; unmapped versions feed the LLM prompt and the
    fingerprint computation.

Pipeline:
  1. Class-conditioned retrieval (in-class neighbors get a similarity boost)
  2. Self-consistency LLM candidate generation
  3. RDChiral template extraction from mapped neighbors + application to
     the (unmapped) test product
  4. Forward verification — LLM judges YES/NO whether reactants -> product

Important: run_inference_batch must use temperature > 0 for generation calls.
Dependencies: pip install rdchiral pandas
"""

import json
import os
import re
from collections import Counter

import pandas as pd

try:
    from rdkit import Chem
except Exception:
    Chem = None

try:
    from rdchiral.template_extractor import extract_from_reaction
    from rdchiral.main import rdchiralReaction, rdchiralReactants, rdchiralRun
    RDCHIRAL_AVAILABLE = True
except ImportError:
    RDCHIRAL_AVAILABLE = False

from _retro_core import (
    get_model_short, load_model, unload_model, run_inference_batch,
    FINGERPRINTS, compute_fingerprint, mol_from_smiles, tanimoto_sim,
    SYSTEM_PROMPT, build_prompt_zero_shot, build_prompt_cot,
    parse_reactants_zero_shot, parse_reactants_cot,
    is_exact_match,
    load_test_csv,
)


# =========================
# Paths and run config
# =========================
DATASET_NAME = "uspto50k"
BASE_DIR = "/home/jchan51/ChemLLM/GPM/Benchmarks/ChemLLMBench/data/retro"
TRAIN_PICKLE = f"{BASE_DIR}/uspto_50.pickle"
TEST_CSV = f"{BASE_DIR}/uspto50k_retro_test.csv"
OUTPUT_DIR = "/home/jchan51/ChemLLM/GPM/Baseline_2/retrosynthesis/results/classcond_forward_templates"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONDITION = "classcond_forward_templates"

MODELS_TO_RUN = [
    "gpt-4o-mini",
    "gpt-5.4-nano",
]
K_VALUES = [3]
PROMPT_TYPES = ["zero_shot", "cot"]
BATCH_SIZE = 8
TEST_LIMIT = None

MAX_NEW_TOKENS = {"zero_shot": 256, "cot": 512}
MAX_NEW_TOKENS_CLASS = 128
MAX_NEW_TOKENS_VERIFY = 32

N_CANDIDATES = 5
N_VERIFY_VOTES = 3
TOP_K_CLASSES = 2
CLASS_BOOST = 0.15

MAX_TEMPLATE_OUTCOMES = 5
MAX_UNIQUE_FOR_VERIFY = 10

REACTION_CLASSES = {
    1: "Heteroatom alkylation and arylation",
    2: "Acylation and related processes",
    3: "C-C bond formation",
    4: "Heterocycle formation",
    5: "Protections",
    6: "Deprotections",
    7: "Reductions",
    8: "Oxidations",
    9: "Functional group interconversion (FGI)",
    10: "Functional group addition (FGA)",
}


# =========================
# Custom training pool loader (DataFrame -> dicts)
# =========================
_RXN_TYPE_RE = re.compile(r"RX_?(\d+)")


def parse_reaction_type(value):
    """Parse strings like '<RX_1>' or 'RX_6' into an integer 1-10. Returns None on failure."""
    if value is None:
        return None
    s = str(value)
    m = _RXN_TYPE_RE.search(s)
    if not m:
        return None
    try:
        c = int(m.group(1))
        if 1 <= c <= 10:
            return c
    except Exception:
        pass
    return None


def mol_to_unmapped_smiles(mol):
    """Strip atom maps and return canonical SMILES."""
    if mol is None:
        return None
    m = Chem.Mol(mol)
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def mol_to_mapped_smiles(mol):
    """Return SMILES with atom maps preserved (if present)."""
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def load_train_pool_direct(pickle_path, split="train"):
    """Load the USPTO-50K DataFrame and return a list of dicts with mapped+unmapped SMILES and class."""
    print(f"Loading train pool from {pickle_path}...")
    df = pd.read_pickle(pickle_path)
    if "set" in df.columns:
        sub = df[df["set"] == split]
    else:
        sub = df
    print(f"  {len(sub)} rows in split='{split}'")

    out = []
    n_mapped = 0
    for _, row in sub.iterrows():
        try:
            r_mol = row["reactants_mol"]
            p_mol = row["products_mol"]
            if r_mol is None or p_mol is None:
                continue

            r_smi_mapped = mol_to_mapped_smiles(r_mol)
            p_smi_mapped = mol_to_mapped_smiles(p_mol)
            r_smi = mol_to_unmapped_smiles(r_mol)
            p_smi = mol_to_unmapped_smiles(p_mol)

            if not r_smi or not p_smi:
                continue

            has_map = (":" in (r_smi_mapped or "") and "]" in (r_smi_mapped or ""))
            if has_map:
                n_mapped += 1

            cls = parse_reaction_type(row.get("reaction_type"))

            out.append({
                "product": p_smi,
                "reactants": r_smi,
                "product_mapped": p_smi_mapped,
                "reactants_mapped": r_smi_mapped,
                "class": cls,
            })
        except Exception:
            continue

    print(f"  {len(out)} valid reactions, {n_mapped} with atom maps in SMILES")
    if out:
        sample = out[0]
        snip_r = (sample["reactants_mapped"] or "")[:120]
        snip_p = (sample["product_mapped"] or "")[:120]
        print(f"  Sample mapped SMILES: {snip_r} >> {snip_p}")
        n_classed = sum(1 for e in out if e["class"] is not None)
        print(f"  Class labels: {n_classed}/{len(out)} parsed from reaction_type")
    return out


# =========================
# Class prediction prompt + parsing
# =========================
def build_class_prediction_prompt(product_smi):
    classes_text = "\n".join(f"  {i}. {name}" for i, name in REACTION_CLASSES.items())
    return f"""You are a synthetic organic chemist. Given a product SMILES, predict which reaction class(es) most likely produced it in a one-step synthesis.

Reaction classes:
{classes_text}

Product: {product_smi}

Identify the two most likely reaction classes. Respond in exactly this format and nothing else:
Top class: <number 1-10>
Second class: <number 1-10>
"""


_TOP_RE = re.compile(r"top\s*class\s*[:\-]\s*(\d+)", re.I)
_SECOND_RE = re.compile(r"second\s*class\s*[:\-]\s*(\d+)", re.I)


def parse_predicted_classes(text, top_k=TOP_K_CLASSES):
    out = []
    if not text:
        return out
    for regex in (_TOP_RE, _SECOND_RE):
        m = regex.search(text)
        if m:
            try:
                c = int(m.group(1))
            except Exception:
                continue
            if 1 <= c <= 10 and c not in out:
                out.append(c)
    if not out:
        for line in text.splitlines():
            for m in re.finditer(r"\b([1-9]|10)\b", line):
                c = int(m.group(1))
                if c not in out:
                    out.append(c)
                if len(out) >= top_k:
                    break
            if len(out) >= top_k:
                break
    return out[:top_k]


def predict_classes_for_products(products, batch_size=BATCH_SIZE):
    unique = list(dict.fromkeys(products))
    out = {}
    print(f"  Predicting reaction classes for {len(unique)} unique products...", flush=True)
    for start in range(0, len(unique), batch_size):
        chunk = unique[start:start + batch_size]
        prompts = [build_class_prediction_prompt(p) for p in chunk]
        responses = run_inference_batch(
            SYSTEM_PROMPT, prompts, max_new_tokens=MAX_NEW_TOKENS_CLASS
        )
        for p, resp in zip(chunk, responses):
            out[p] = parse_predicted_classes(resp)
        done = min(start + batch_size, len(unique))
        if done % 64 == 0 or done == len(unique):
            print(f"    {done}/{len(unique)}", flush=True)
    return out


# =========================
# Class-conditioned retrieval
# =========================
def retrieve_top_k_classcond(
    query_fp, train_with_fp, k, predicted_classes,
    class_boost=CLASS_BOOST, exclude_product=None,
):
    if query_fp is None or not train_with_fp:
        return []
    use_class = bool(predicted_classes)
    scored = []
    for entry in train_with_fp:
        if exclude_product and entry["product"] == exclude_product:
            continue
        sim = tanimoto_sim(query_fp, entry["fp"])
        cls = entry.get("class")
        score = sim
        if use_class and cls is not None and cls in predicted_classes:
            rank = predicted_classes.index(cls)
            score = sim + class_boost * (1.0 - 0.5 * rank)
        scored.append({
            "product": entry["product"],
            "reactants": entry["reactants"],
            "product_mapped": entry.get("product_mapped"),
            "reactants_mapped": entry.get("reactants_mapped"),
            "sim": sim,
            "class": cls,
            "score": score,
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


# =========================
# Canonicalization
# =========================
def canonicalize_reactants(s):
    if not s:
        return None
    s = str(s).strip().strip('"').strip("'").strip("`").strip()
    s = re.sub(r"^(reactants?\s*[:\-]\s*)", "", s, flags=re.I).strip()
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
    if not s:
        return None
    parts = [p.strip() for p in s.split(".") if p.strip()]
    if not parts:
        return None
    if Chem is None:
        return ".".join(sorted(parts))
    out_parts = []
    for part in parts:
        mol = Chem.MolFromSmiles(part)
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        out_parts.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    return ".".join(sorted(out_parts))


# =========================
# Self-consistency generation
# =========================
def generate_candidates(prompt, n_samples, max_new, prompt_type):
    prompts = [prompt] * n_samples
    responses = run_inference_batch(SYSTEM_PROMPT, prompts, max_new_tokens=max_new)
    out = []
    for resp in responses:
        if prompt_type == "cot":
            pred, reasoning = parse_reactants_cot(resp)
        else:
            pred = parse_reactants_zero_shot(resp)
            reasoning = None
        out.append({
            "raw": pred,
            "canonical": canonicalize_reactants(pred),
            "reasoning": reasoning,
            "model_output": resp,
            "source": "llm",
        })
    return out


# =========================
# Forward verification
# =========================
def build_verification_prompt(product_smi, reactants_smi):
    return f"""You are an expert synthetic organic chemist. Assess whether the following one-step retrosynthesis is chemically plausible.

Reactants: {reactants_smi}
Product: {product_smi}

Under standard reaction conditions, would these reactants react to give the product as the main product of a single forward reaction step? Consider feasibility, selectivity, and reagent compatibility.

Respond with exactly one word: YES or NO.
"""


def parse_yes_no(text):
    if not text:
        return None
    m = re.search(r"\b(YES|NO)\b", text.upper())
    return m.group(1) if m else None


def verify_candidates(product_smi, canonical_candidates, n_votes, batch_size=BATCH_SIZE):
    if not canonical_candidates:
        return []
    prompts, owner = [], []
    for i, cand in enumerate(canonical_candidates):
        p = build_verification_prompt(product_smi, cand)
        for _ in range(n_votes):
            prompts.append(p)
            owner.append(i)
    responses = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        responses.extend(run_inference_batch(
            SYSTEM_PROMPT, chunk, max_new_tokens=MAX_NEW_TOKENS_VERIFY
        ))
    yes = [0] * len(canonical_candidates)
    total = [0] * len(canonical_candidates)
    votes = [[] for _ in canonical_candidates]
    for resp, i in zip(responses, owner):
        ans = parse_yes_no(resp)
        votes[i].append(ans)
        total[i] += 1
        if ans == "YES":
            yes[i] += 1
    results = []
    for i, cand in enumerate(canonical_candidates):
        n = total[i] or 1
        results.append({
            "canonical": cand,
            "yes_count": yes[i],
            "total_votes": total[i],
            "yes_rate": yes[i] / n,
            "votes": votes[i],
        })
    return results


# =========================
# Template extraction + application
# =========================
_template_cache = {}
_template_apply_cache = {}
_template_stats = {"extracted": 0, "extraction_failed": 0, "applied": 0, "no_match": 0}


def extract_template(product_mapped, reactants_mapped):
    if not RDCHIRAL_AVAILABLE or not product_mapped or not reactants_mapped:
        return None
    key = (product_mapped, reactants_mapped)
    if key in _template_cache:
        return _template_cache[key]
    template = None
    try:
        reaction = {"_id": 0, "products": product_mapped, "reactants": reactants_mapped}
        out = extract_from_reaction(reaction)
        if out and out.get("reaction_smarts"):
            template = out["reaction_smarts"]
            _template_stats["extracted"] += 1
        else:
            _template_stats["extraction_failed"] += 1
    except Exception:
        _template_stats["extraction_failed"] += 1
    _template_cache[key] = template
    return template


def apply_template(template_smarts, test_product_smi):
    if not RDCHIRAL_AVAILABLE or not template_smarts or not test_product_smi:
        return []
    key = (template_smarts, test_product_smi)
    if key in _template_apply_cache:
        return _template_apply_cache[key]
    outcomes = []
    try:
        rxn = rdchiralReaction(template_smarts)
        reactants_obj = rdchiralReactants(test_product_smi)
        result = rdchiralRun(rxn, reactants_obj)
        outcomes = [o for o in result if o]
        if outcomes:
            _template_stats["applied"] += 1
        else:
            _template_stats["no_match"] += 1
    except Exception:
        _template_stats["no_match"] += 1
    outcomes = outcomes[:MAX_TEMPLATE_OUTCOMES]
    _template_apply_cache[key] = outcomes
    return outcomes


def generate_template_candidates(test_product_smi, neighbors):
    out = []
    for n in neighbors:
        template = extract_template(n.get("product_mapped"), n.get("reactants_mapped"))
        if not template:
            continue
        for outcome in apply_template(template, test_product_smi):
            out.append({
                "raw": outcome,
                "canonical": canonicalize_reactants(outcome),
                "source": "template",
                "template": template,
                "from_neighbor_product": n["product"],
                "from_neighbor_reactants": n["reactants"],
                "model_output": None,
                "reasoning": None,
            })
    return out


# =========================
# Winner selection
# =========================
def select_winner(all_candidates, verification_results):
    freq = Counter()
    for r in all_candidates:
        if r["canonical"]:
            freq[r["canonical"]] += 1
    if not verification_results:
        if freq:
            return freq.most_common(1)[0][0], None
        for r in all_candidates:
            if r["raw"]:
                return r["raw"], None
        return None, None
    ranked = sorted(
        verification_results,
        key=lambda v: (v["yes_rate"], freq[v["canonical"]]),
        reverse=True,
    )
    return ranked[0]["canonical"], ranked


def find_source(predicted_reactants, all_candidates):
    if not predicted_reactants:
        return "fallback"
    for c in all_candidates:
        if c.get("canonical") == predicted_reactants or c.get("raw") == predicted_reactants:
            return c.get("source", "unknown")
    return "fallback"


# =========================
# Main
# =========================
def main():
    if not RDCHIRAL_AVAILABLE:
        raise RuntimeError("rdchiral not installed. Run: pip install rdchiral")

    train_pool = load_train_pool_direct(TRAIN_PICKLE, split="train")
    test_examples = load_test_csv(TEST_CSV)
    if TEST_LIMIT is not None:
        test_examples = test_examples[:TEST_LIMIT]
    print(f"{DATASET_NAME}: {len(test_examples)} test reactions")

    has_class_labels = any(e["class"] is not None for e in train_pool[:200])
    print(f"Training pool reaction class labels detected: {has_class_labels}")

    # Probe template extractability on the mapped SMILES.
    sample_n = min(50, len(train_pool))
    probe_ok = sum(
        1 for e in train_pool[:sample_n]
        if extract_template(e["product_mapped"], e["reactants_mapped"])
    )
    print(
        f"Template extraction probe: {probe_ok}/{sample_n} succeeded "
        f"({100*probe_ok/sample_n:.0f}%)"
    )
    for kk in list(_template_stats.keys()):
        _template_stats[kk] = 0
    _template_cache.clear()
    _template_apply_cache.clear()

    print(f"\nPrecomputing fingerprints over {len(FINGERPRINTS)} types...")
    fp_data = {}
    for fp_name in FINGERPRINTS:
        print(f"  Computing {fp_name}...", flush=True)
        train_with_fp = []
        for entry in train_pool:
            mol = mol_from_smiles(entry["product"])
            fp = compute_fingerprint(mol, fp_name)
            if fp is None:
                continue
            train_with_fp.append({
                "product": entry["product"],
                "reactants": entry["reactants"],
                "product_mapped": entry["product_mapped"],
                "reactants_mapped": entry["reactants_mapped"],
                "fp": fp,
                "class": entry["class"],
            })
        test_fps = {}
        for _, prod, _ in test_examples:
            if prod in test_fps:
                continue
            mol = mol_from_smiles(prod)
            test_fps[prod] = compute_fingerprint(mol, fp_name)
        fp_data[fp_name] = {"train": train_with_fp, "test_fps": test_fps}
        n_test_valid = sum(1 for v in test_fps.values() if v is not None)
        print(f"    train={len(train_with_fp)}, test={n_test_valid}/{len(test_fps)}")

    for model_name in MODELS_TO_RUN:
        print(f"\n{'#' * 60}\nMODEL: {model_name}\n{'#' * 60}")
        model_short = get_model_short(model_name)

        all_done = all(
            os.path.exists(os.path.join(
                OUTPUT_DIR,
                f"{model_short}_{DATASET_NAME}_{CONDITION}_{fp}_k{k}_{pt}.jsonl"
            )) for fp in FINGERPRINTS for k in K_VALUES for pt in PROMPT_TYPES
        )
        if all_done:
            print(f"[SKIP] all outputs exist for {model_name}")
            continue

        load_model(model_name)

        if has_class_labels:
            test_products = [prod for _, prod, _ in test_examples]
            predicted_class_map = predict_classes_for_products(test_products)
        else:
            predicted_class_map = {prod: [] for _, prod, _ in test_examples}

        for prompt_type in PROMPT_TYPES:
            build_prompt = build_prompt_cot if prompt_type == "cot" else build_prompt_zero_shot
            max_new = MAX_NEW_TOKENS[prompt_type]

            for fp_name in FINGERPRINTS:
                train_with_fp = fp_data[fp_name]["train"]
                test_fps = fp_data[fp_name]["test_fps"]

                for k in K_VALUES:
                    out_name = f"{model_short}_{DATASET_NAME}_{CONDITION}_{fp_name}_k{k}_{prompt_type}.jsonl"
                    out_path = os.path.join(OUTPUT_DIR, out_name)
                    if os.path.exists(out_path):
                        print(f"  [SKIP] {out_name}")
                        continue
                    print(
                        f"  Running fp={fp_name}, k={k}, prompt={prompt_type}, "
                        f"N_cand={N_CANDIDATES}, N_verify={N_VERIFY_VOTES}, templates=on"
                    )

                    final_outputs = []
                    n_template_cands_total = 0
                    n_llm_has_truth = 0
                    n_template_has_truth = 0

                    for n_done, (idx, prod, react) in enumerate(test_examples, 1):
                        qfp = test_fps.get(prod)
                        pred_classes = predicted_class_map.get(prod, [])

                        neighbors = retrieve_top_k_classcond(
                            qfp, train_with_fp, k, pred_classes, exclude_product=prod,
                        )
                        prompt_neighbors = [
                            (n["product"], n["reactants"], n["sim"]) for n in neighbors
                        ]
                        up = build_prompt(prod, neighbors=prompt_neighbors)

                        llm_candidates = generate_candidates(
                            up, n_samples=N_CANDIDATES, max_new=max_new,
                            prompt_type=prompt_type,
                        )
                        template_candidates = generate_template_candidates(prod, neighbors)
                        n_template_cands_total += len(template_candidates)
                        all_candidates = llm_candidates + template_candidates

                        true_canon = canonicalize_reactants(react)
                        if true_canon:
                            if any(c["canonical"] == true_canon and c["source"] == "llm"
                                   for c in all_candidates):
                                n_llm_has_truth += 1
                            if any(c["canonical"] == true_canon and c["source"] == "template"
                                   for c in all_candidates):
                                n_template_has_truth += 1

                        unique_canon, seen = [], set()
                        for c in all_candidates:
                            cc = c["canonical"]
                            if cc and cc not in seen:
                                seen.add(cc)
                                unique_canon.append(cc)
                                if len(unique_canon) >= MAX_UNIQUE_FOR_VERIFY:
                                    break

                        verification = verify_candidates(prod, unique_canon, n_votes=N_VERIFY_VOTES)
                        predicted_reactants, ranked = select_winner(all_candidates, verification)

                        if not predicted_reactants:
                            for c in all_candidates:
                                if c["raw"]:
                                    predicted_reactants = c["raw"]
                                    break

                        winning_source = find_source(predicted_reactants, all_candidates)
                        eval_info = is_exact_match(predicted_reactants, react)

                        row = {
                            "id": idx,
                            "product": prod,
                            "true_reactants": react,
                            "dataset": DATASET_NAME,
                            "condition": CONDITION,
                            "fingerprint": fp_name,
                            "k": k,
                            "prompt_type": prompt_type,
                            "n_candidates_llm": N_CANDIDATES,
                            "n_candidates_template": len(template_candidates),
                            "n_verify_votes": N_VERIFY_VOTES,
                            "class_boost": CLASS_BOOST,
                            "predicted_classes": pred_classes,
                            "retrieved": [
                                {"product": n["product"], "reactants": n["reactants"],
                                 "similarity": n["sim"], "class": n["class"], "score": n["score"]}
                                for n in neighbors
                            ],
                            "llm_candidates": [
                                {"raw": c["raw"], "canonical": c["canonical"],
                                 "model_output": c["model_output"], "reasoning": c.get("reasoning")}
                                for c in llm_candidates
                            ],
                            "template_candidates": [
                                {"raw": c["raw"], "canonical": c["canonical"],
                                 "template": c["template"],
                                 "from_neighbor_product": c["from_neighbor_product"]}
                                for c in template_candidates
                            ],
                            "verification": verification,
                            "predicted_reactants": predicted_reactants,
                            "winning_source": winning_source,
                            "predicted_valid": eval_info["predicted_valid"],
                            "exact_match": eval_info["match"],
                        }
                        final_outputs.append(row)

                        if n_done % 16 == 0 or n_done == len(test_examples):
                            print(f"    {n_done}/{len(test_examples)}", flush=True)

                    with open(out_path, "w", encoding="utf-8") as f:
                        for row in final_outputs:
                            f.write(json.dumps(row) + "\n")

                    n_match = sum(1 for r in final_outputs if r["exact_match"])
                    n_valid = sum(1 for r in final_outputs if r["predicted_valid"])
                    n_won_template = sum(
                        1 for r in final_outputs
                        if r["winning_source"] == "template" and r["exact_match"]
                    )
                    n_won_llm = sum(
                        1 for r in final_outputs
                        if r["winning_source"] == "llm" and r["exact_match"]
                    )
                    avg_template_cands = n_template_cands_total / max(1, len(final_outputs))

                    print(f"  Saved {len(final_outputs)} rows -> {out_name}")
                    print(f"    Exact match: {n_match}/{len(final_outputs)} | "
                          f"Valid SMILES: {n_valid}/{len(final_outputs)}")
                    print(f"    Avg template candidates / row: {avg_template_cands:.1f}")
                    print(f"    Truth-in-LLM-stream: {n_llm_has_truth}/{len(final_outputs)} | "
                          f"Truth-in-template-stream: {n_template_has_truth}/{len(final_outputs)}")
                    print(f"    Correct wins by source: template={n_won_template}, llm={n_won_llm}")

        unload_model()

    print(f"\nFinal template stats: {_template_stats}")


if __name__ == "__main__":
    main()