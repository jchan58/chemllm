"""
retrieval_classcond_forward.py — Retrosynthesis with reaction-class-conditioned
retrieval and forward-direction verification reranking.

Pipeline per test product P:
  1. Predict the top-K reaction classes for P with the LLM (cached per model).
  2. Retrieve k nearest training products by Tanimoto similarity, with an
     additive similarity boost for training entries whose reaction class
     matches a predicted class (soft filter — out-of-class neighbors are
     not dropped, just penalized).
  3. Generate N_CANDIDATES reactant predictions via self-consistency: send
     the same prompt N times and rely on the wrapper's sampling temperature
     for diversity. *Important*: your `run_inference_batch` must NOT be at
     temperature 0, or self-consistency degenerates to a single answer.
  4. Canonicalize and deduplicate candidates with RDKit.
  5. Forward-verify each unique canonical candidate: ask the LLM in a fresh
     prompt whether (reactants -> product) is plausible under standard
     conditions. Take N_VERIFY_VOTES yes/no samples per candidate.
  6. Select the candidate with the highest YES-rate. Ties broken by sample
     frequency (i.e. how often that canonical answer appeared in step 3).

Cost note:
  Per test product this costs ~1 class call (amortized) + N_CANDIDATES
  generation calls + (#unique * N_VERIFY_VOTES) verification calls. With
  defaults that's ~1 + 5 + 9 = 15 short calls per example. For initial
  experiments narrow K_VALUES / FINGERPRINTS / PROMPT_TYPES before running
  the full sweep.

Output: ./results/classcond_forward/{model}_{dataset}_classcond_forward_{fp}_k{k}_{prompt}.jsonl
Resume-skip: existing output files are not overwritten.
"""

import json
import os
import re
from collections import Counter

try:
    from rdkit import Chem
except Exception:
    Chem = None

from _retro_core import (
    get_model_short, load_model, unload_model, run_inference_batch,
    FINGERPRINTS, compute_fingerprint, mol_from_smiles, tanimoto_sim,
    SYSTEM_PROMPT, build_prompt_zero_shot, build_prompt_cot,
    parse_reactants_zero_shot, parse_reactants_cot,
    is_exact_match,
    load_train_pool, load_test_csv,
)


# =========================
# Paths
# =========================
DATASET_NAME = "uspto50k"
BASE_DIR = "/home/jchan51/ChemLLM/GPM/Benchmarks/ChemLLMBench/data/retro"
TRAIN_PICKLE = f"{BASE_DIR}/uspto_50.pickle"
TEST_CSV = f"{BASE_DIR}/uspto50k_retro_test.csv"
OUTPUT_DIR = "/home/jchan51/ChemLLM/GPM/Baseline_2/retrosynthesis/results/classcond_forward"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONDITION = "classcond_forward"


# =========================
# Run config
# =========================
MODELS_TO_RUN = [
    "gpt-4o-mini",
    "gpt-5.4-nano",  # double-check this name resolves in your wrapper
]

# Recommend narrowing these to k=3 + one or two FPs for the first pass —
# self-consistency + verification multiply runtime.
K_VALUES = [3]
PROMPT_TYPES = ["zero_shot", "cot"]
BATCH_SIZE = 8
TEST_LIMIT = None

MAX_NEW_TOKENS = {"zero_shot": 256, "cot": 512}
MAX_NEW_TOKENS_CLASS = 128
MAX_NEW_TOKENS_VERIFY = 32

# Self-consistency + verification hyperparameters
N_CANDIDATES = 5            # diverse samples per test product
N_VERIFY_VOTES = 3          # forward-verification yes/no votes per unique candidate
TOP_K_CLASSES = 2           # use top-K predicted reaction classes
CLASS_BOOST = 0.15          # additive Tanimoto boost for in-class neighbors

# Schneider 10-class reaction taxonomy (USPTO-50K)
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
# Class handling
# =========================
def get_train_class(entry):
    """Try several common field names for the reaction class label."""
    for key in ("class", "rxn_class", "reaction_type", "reaction_class", "class_id"):
        v = entry.get(key) if isinstance(entry, dict) else None
        if v is None:
            continue
        if isinstance(v, str):
            v = v.strip()
            if v.isdigit():
                return int(v)
            # Some pickles encode as 'UNK' for unknown — skip.
            return None
        try:
            return int(v)
        except Exception:
            return None
    return None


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
    """Extract ordered class numbers (1-10) from the LLM response."""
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
    # Last-resort fallback: any plausible class number in the response.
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
    """Run the LLM classifier across unique test products. Returns {product: [classes]}."""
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
    query_fp,
    train_with_fp,
    k,
    predicted_classes,
    class_boost=CLASS_BOOST,
    exclude_product=None,
):
    """
    Top-k retrieval by Tanimoto similarity with a soft class boost.

    score = sim + class_boost * (1.0 - 0.5 * rank_in_predicted_classes)
    so top class gets the full boost and second class gets half. Falls back
    to pure Tanimoto when predicted_classes is empty or the training pool
    lacks class labels.

    Returns list of (product, reactants, sim, class, score).
    """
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
        scored.append((entry["product"], entry["reactants"], sim, cls, score))
    scored.sort(key=lambda x: x[4], reverse=True)
    return scored[:k]


# =========================
# Canonicalization
# =========================
def canonicalize_reactants(s):
    """Return canonical SMILES with fragments sorted, or None if invalid."""
    if not s:
        return None
    s = str(s).strip().strip('"').strip("'").strip("`").strip()
    s = re.sub(r"^(reactants?\s*[:\-]\s*)", "", s, flags=re.I).strip()
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()  # drop trailing parenthetical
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
        out_parts.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
    return ".".join(sorted(out_parts))


# =========================
# Self-consistency generation
# =========================
def generate_candidates(prompt, n_samples, max_new, prompt_type):
    """
    Send the same prompt n_samples times in one batch and parse each output.
    Diversity comes from the wrapper's sampling temperature.
    """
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
    """
    For each unique canonical candidate, run n_votes forward verifications and
    tally YES responses. Returns a list of dicts ordered by input order.
    """
    if not canonical_candidates:
        return []

    prompts = []
    owner = []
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


def select_winner(candidate_records, verification_results):
    """Pick best canonical: max yes_rate, tiebreak on sample frequency."""
    freq = Counter()
    for r in candidate_records:
        if r["canonical"]:
            freq[r["canonical"]] += 1

    if not verification_results:
        if freq:
            return freq.most_common(1)[0][0], None
        for r in candidate_records:
            if r["raw"]:
                return r["raw"], None
        return None, None

    ranked = sorted(
        verification_results,
        key=lambda v: (v["yes_rate"], freq[v["canonical"]]),
        reverse=True,
    )
    return ranked[0]["canonical"], ranked


# =========================
# Main
# =========================
def main():
    train_pool = load_train_pool(TRAIN_PICKLE)
    test_examples = load_test_csv(TEST_CSV)
    if TEST_LIMIT is not None:
        test_examples = test_examples[:TEST_LIMIT]
    print(f"{DATASET_NAME}: {len(test_examples)} test reactions")

    # Detect class labels on the train pool.
    has_class_labels = False
    for e in train_pool[:50]:
        if get_train_class(e) is not None:
            has_class_labels = True
            break
    print(f"Training pool reaction class labels detected: {has_class_labels}")

    # Precompute fingerprints with class attached.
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
                "fp": fp,
                "class": get_train_class(entry) if has_class_labels else None,
            })
        test_fps = {}
        for _, prod, _ in test_examples:
            if prod in test_fps:
                continue
            mol = mol_from_smiles(prod)
            test_fps[prod] = compute_fingerprint(mol, fp_name)
        fp_data[fp_name] = {"train": train_with_fp, "test_fps": test_fps}
        n_test_valid = sum(1 for v in test_fps.values() if v is not None)
        n_train_classed = sum(1 for e in train_with_fp if e["class"] is not None)
        print(
            f"    train={len(train_with_fp)} ({n_train_classed} class-labeled), "
            f"test={n_test_valid}/{len(test_fps)}"
        )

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

        # Predict classes once per model and reuse across the sweep.
        if has_class_labels:
            test_products = [prod for _, prod, _ in test_examples]
            predicted_class_map = predict_classes_for_products(test_products)
        else:
            predicted_class_map = {prod: [] for _, prod, _ in test_examples}
            print("  No class labels on train pool — class boost disabled.")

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
                        f"N_cand={N_CANDIDATES}, N_verify={N_VERIFY_VOTES}, "
                        f"class_boost={CLASS_BOOST}"
                    )

                    final_outputs = []
                    for n_done, (idx, prod, react) in enumerate(test_examples, 1):
                        qfp = test_fps.get(prod)
                        pred_classes = predicted_class_map.get(prod, [])

                        neighbors = retrieve_top_k_classcond(
                            qfp, train_with_fp, k, pred_classes, exclude_product=prod,
                        )
                        prompt_neighbors = [(p, r, sim) for p, r, sim, _, _ in neighbors]
                        up = build_prompt(prod, neighbors=prompt_neighbors)

                        candidates = generate_candidates(
                            up, n_samples=N_CANDIDATES, max_new=max_new,
                            prompt_type=prompt_type,
                        )

                        unique_canon, seen = [], set()
                        for c in candidates:
                            cc = c["canonical"]
                            if cc and cc not in seen:
                                seen.add(cc)
                                unique_canon.append(cc)

                        verification = verify_candidates(
                            prod, unique_canon, n_votes=N_VERIFY_VOTES,
                        )

                        predicted_reactants, ranked = select_winner(candidates, verification)

                        # Final fallback if no canonical candidate could be parsed.
                        if not predicted_reactants:
                            for c in candidates:
                                if c["raw"]:
                                    predicted_reactants = c["raw"]
                                    break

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
                            "n_candidates": N_CANDIDATES,
                            "n_verify_votes": N_VERIFY_VOTES,
                            "class_boost": CLASS_BOOST,
                            "predicted_classes": pred_classes,
                            "retrieved": [
                                {
                                    "product": p, "reactants": r,
                                    "similarity": sim, "class": cls, "score": score,
                                }
                                for p, r, sim, cls, score in neighbors
                            ],
                            "candidates": [
                                {
                                    "raw": c["raw"],
                                    "canonical": c["canonical"],
                                    "model_output": c["model_output"],
                                    "reasoning": c.get("reasoning"),
                                }
                                for c in candidates
                            ],
                            "verification": verification,
                            "predicted_reactants": predicted_reactants,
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
                    print(f"  Saved {len(final_outputs)} rows -> {out_name}")
                    print(
                        f"    Exact match: {n_match}/{len(final_outputs)} | "
                        f"Valid SMILES: {n_valid}/{len(final_outputs)}"
                    )

        unload_model()


if __name__ == "__main__":
    main()