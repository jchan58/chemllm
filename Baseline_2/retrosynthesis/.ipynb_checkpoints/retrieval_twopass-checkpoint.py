"""
retrieval_twopass.py — Two-pass retrosynthesis with REACTANT-similarity retrieval.

Strategy:
  Pass 1: Ask the LLM for a rough retrosynthesis (no examples). The output is
          a guess at the reactants.
  Pass 2: Compute a fingerprint over the Pass 1 reactant guess; find training
          reactions with similar REACTANTS; use those as ICL examples; re-prompt
          the LLM for a refined retrosynthesis.

If Pass 1 produces invalid SMILES, fall back to product-side retrieval for that
molecule (marked `pass1_fallback: true` in the JSONL row).

Same model performs both passes.

Pass 1 results are cached per model so they're not re-run across different
(fp, k, prompt) configurations:
  - Cache: ./results/pass1_cache/{model_short}_pass1_{prompt_type}.jsonl
  - One Pass 1 call per (test_molecule, model, prompt_type)

Sweeps over the same dimensions as retrieval_product.py:
  - 8 fingerprints
  - 3 k-values (1, 3, 5)
  - 2 prompt types (zero_shot, cot) — affects both passes

Output (Pass 2 results):
  ./results/{model}_uspto50k_retrieval_twopass_{fp}_k{k}_{prompt}.jsonl
Resume-skip applies at the (fp, k, prompt) granularity.
"""

import json
import os

from _retro_core import (
    get_model_short, load_model, unload_model, run_inference_batch,
    FINGERPRINTS, compute_fingerprint, mol_from_smiles, tanimoto_sim,
    fingerprint_for_reactant_string,
    SYSTEM_PROMPT, build_prompt_zero_shot, build_prompt_cot,
    parse_reactants_zero_shot, parse_reactants_cot,
    canonical_reactant_set, is_exact_match,
    load_train_pool, load_test_csv,
)


# =========================
# Task config
# =========================
DATASET_NAME = "uspto50k"
BASE_DIR = "/home/jchan51/ChemLLM/GPM/Benchmarks/ChemLLMBench/data/retro"
TRAIN_PICKLE = f"{BASE_DIR}/uspto_50.pickle"
TEST_CSV = f"{BASE_DIR}/uspto50k_retro_test.csv"

OUTPUT_DIR = "/home/jchan51/ChemLLM/GPM/Baseline_2/retrosynthesis/results/two_pass"
CACHE_DIR = os.path.join(OUTPUT_DIR, "pass1_cache")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

CONDITION = "retrieval_twopass"


# =========================
# Run config
# =========================
MODELS_TO_RUN = [
    # "meta-llama/Llama-3.2-3B-Instruct",
    # "Qwen/Qwen3-4B-Instruct-2507",
    # "mistralai/Mistral-7B-Instruct-v0.3",
    # "AI4Chem/ChemLLM-7B-Chat",
    # "OpenDFM/ChemDFM-v1.0-13B",
    "gpt-4o-mini",
    "gpt-5.4-nano",
]

K_VALUES = [1, 3, 5]
PROMPT_TYPES = ["zero_shot", "cot"]
BATCH_SIZE = 8
TEST_LIMIT = None
MAX_NEW_TOKENS = {"zero_shot": 256, "cot": 512}


def run_pass1(model_short, prompt_type, test_examples):
    """
    Run Pass 1 (zero-shot, no examples). Cache and return list of dicts:
      {id, product, true_reactants, pass1_output, pass1_reactants}
    Re-uses cached results if available.
    """
    cache_path = os.path.join(CACHE_DIR, f"{model_short}_pass1_{prompt_type}.jsonl")
    if os.path.exists(cache_path):
        print(f"  Loading Pass 1 from cache: {cache_path}")
        rows = []
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if len(rows) == len(test_examples):
            return rows
        print(f"  Cache had {len(rows)} rows but {len(test_examples)} test examples; re-running")

    print(f"  Running Pass 1 (model={model_short}, prompt={prompt_type})")
    build_prompt = build_prompt_cot if prompt_type == "cot" else build_prompt_zero_shot
    max_new = MAX_NEW_TOKENS[prompt_type]

    batch_meta = []
    for idx, prod, react in test_examples:
        up = build_prompt(prod, neighbors=None)
        batch_meta.append((idx, prod, react, up))

    pass1_rows = []
    for batch_start in range(0, len(batch_meta), BATCH_SIZE):
        batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
        user_prompts = [b[3] for b in batch]
        outs = run_inference_batch(SYSTEM_PROMPT, user_prompts, max_new_tokens=max_new)
        for (idx, prod, react, _), mo in zip(batch, outs):
            if prompt_type == "cot":
                pass1_reactants, _reasoning = parse_reactants_cot(mo)
            else:
                pass1_reactants = parse_reactants_zero_shot(mo)
            pass1_rows.append({
                "id": idx,
                "product": prod,
                "true_reactants": react,
                "pass1_output": mo,
                "pass1_reactants": pass1_reactants,
            })
        done = min(batch_start + BATCH_SIZE, len(batch_meta))
        if done % 16 == 0 or done == len(batch_meta):
            print(f"    Pass 1: {done}/{len(batch_meta)}")

    with open(cache_path, "w", encoding="utf-8") as f:
        for row in pass1_rows:
            f.write(json.dumps(row) + "\n")
    n_valid = sum(1 for r in pass1_rows if canonical_reactant_set(r["pass1_reactants"]) is not None)
    print(f"  Saved Pass 1 cache: {cache_path}  (valid SMILES: {n_valid}/{len(pass1_rows)})")
    return pass1_rows


def retrieve_top_k(query_fp, train_with_fp, k, exclude_product=None):
    """Top-k by Tanimoto. exclude_product avoids retrieving an identical product."""
    if query_fp is None or not train_with_fp:
        return []
    scored = []
    for entry in train_with_fp:
        if exclude_product and entry["product"] == exclude_product:
            continue
        sim = tanimoto_sim(query_fp, entry["fp"])
        scored.append((entry["product"], entry["reactants"], sim))
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:k]


def main():
    train_pool = load_train_pool(TRAIN_PICKLE)
    test_examples = load_test_csv(TEST_CSV)
    if TEST_LIMIT is not None:
        test_examples = test_examples[:TEST_LIMIT]
    print(f"{DATASET_NAME}: {len(test_examples)} test reactions")

    # Precompute REACTANT-SIDE fingerprints over training pool (for Pass 2 retrieval)
    # and PRODUCT-SIDE fingerprints (for fallback when Pass 1 fails).
    print(f"\nPrecomputing reactant-side AND product-side fingerprints "
          f"over {len(FINGERPRINTS)} types...")
    fp_data = {}  # fp_name -> {"train_reactant": [...], "train_product": [...]}
    for fp_name in FINGERPRINTS:
        print(f"  Computing {fp_name}...", flush=True)
        train_reactant = []
        train_product = []
        for entry in train_pool:
            fp_r = fingerprint_for_reactant_string(entry["reactants"], fp_name)
            if fp_r is not None:
                train_reactant.append({
                    "product": entry["product"],
                    "reactants": entry["reactants"],
                    "fp": fp_r,
                })
            mol_p = mol_from_smiles(entry["product"])
            fp_p = compute_fingerprint(mol_p, fp_name)
            if fp_p is not None:
                train_product.append({
                    "product": entry["product"],
                    "reactants": entry["reactants"],
                    "fp": fp_p,
                })
        fp_data[fp_name] = {
            "train_reactant": train_reactant,
            "train_product": train_product,
        }
        print(f"    train (reactant-side fp): {len(train_reactant)}, "
              f"train (product-side fp, fallback): {len(train_product)}")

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

        # Run Pass 1 once per (model, prompt_type); cache to disk
        pass1_by_prompt = {}
        for prompt_type in PROMPT_TYPES:
            pass1_by_prompt[prompt_type] = run_pass1(model_short, prompt_type, test_examples)

        for prompt_type in PROMPT_TYPES:
            pass1_rows = pass1_by_prompt[prompt_type]
            # Build quick lookup: test product -> pass1 row
            pass1_by_id = {r["id"]: r for r in pass1_rows}

            build_prompt = build_prompt_cot if prompt_type == "cot" else build_prompt_zero_shot
            max_new = MAX_NEW_TOKENS[prompt_type]

            for fp_name in FINGERPRINTS:
                train_reactant = fp_data[fp_name]["train_reactant"]
                train_product = fp_data[fp_name]["train_product"]

                # Precompute query fingerprints from Pass 1 reactant guesses
                # (for this fp_name). Fall back to product fingerprint when invalid.
                # Maps test idx -> (query_fp, fallback_bool)
                test_query_fps = {}
                for r in pass1_rows:
                    fp = None
                    fallback = False
                    if r["pass1_reactants"]:
                        fp = fingerprint_for_reactant_string(r["pass1_reactants"], fp_name)
                    if fp is None:
                        # Fallback: use the product's own fingerprint
                        mol = mol_from_smiles(r["product"])
                        fp = compute_fingerprint(mol, fp_name)
                        fallback = True
                    test_query_fps[r["id"]] = (fp, fallback)

                for k in K_VALUES:
                    out_name = f"{model_short}_{DATASET_NAME}_{CONDITION}_{fp_name}_k{k}_{prompt_type}.jsonl"
                    out_path = os.path.join(OUTPUT_DIR, out_name)
                    if os.path.exists(out_path):
                        print(f"  [SKIP] {out_name}")
                        continue
                    print(f"  Running Pass 2: fp={fp_name}, k={k}, prompt={prompt_type}")

                    batch_meta = []
                    for idx, prod, react in test_examples:
                        qfp, fallback = test_query_fps.get(idx, (None, True))
                        # Choose training pool: reactant-side if Pass 1 produced a valid
                        # reactant fp, product-side if we fell back.
                        train_with_fp = train_product if fallback else train_reactant
                        neighbors = retrieve_top_k(qfp, train_with_fp, k, exclude_product=prod)
                        up = build_prompt(prod, neighbors=neighbors)
                        pass1_row = pass1_by_id.get(idx, {})
                        batch_meta.append({
                            "idx": idx, "product": prod, "true_reactants": react,
                            "neighbors": neighbors, "user_prompt": up,
                            "pass1_fallback": fallback,
                            "pass1_reactants": pass1_row.get("pass1_reactants"),
                            "pass1_output": pass1_row.get("pass1_output"),
                        })

                    final_outputs = []
                    for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                        batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                        user_prompts = [b["user_prompt"] for b in batch]
                        model_outputs = run_inference_batch(
                            SYSTEM_PROMPT, user_prompts, max_new_tokens=max_new
                        )
                        for entry, mo in zip(batch, model_outputs):
                            if prompt_type == "cot":
                                predicted_reactants, reasoning = parse_reactants_cot(mo)
                            else:
                                predicted_reactants = parse_reactants_zero_shot(mo)
                                reasoning = None
                            eval_info = is_exact_match(predicted_reactants, entry["true_reactants"])
                            row = {
                                "id": entry["idx"],
                                "product": entry["product"],
                                "true_reactants": entry["true_reactants"],
                                "dataset": DATASET_NAME,
                                "condition": CONDITION,
                                "fingerprint": fp_name,
                                "k": k,
                                "prompt_type": prompt_type,
                                "pass1_fallback": entry["pass1_fallback"],
                                "pass1_reactants": entry["pass1_reactants"],
                                "pass1_output": entry["pass1_output"],
                                "retrieved": [
                                    {"product": p, "reactants": r, "similarity": s}
                                    for p, r, s in entry["neighbors"]
                                ],
                                "model_output": mo,
                                "predicted_reactants": predicted_reactants,
                                "predicted_valid": eval_info["predicted_valid"],
                                "exact_match": eval_info["match"],
                            }
                            if prompt_type == "cot":
                                row["reasoning"] = reasoning
                            final_outputs.append(row)
                        done = min(batch_start + BATCH_SIZE, len(batch_meta))
                        if done % 16 == 0 or done == len(batch_meta):
                            print(f"    {done}/{len(batch_meta)}")

                    with open(out_path, "w", encoding="utf-8") as f:
                        for row in final_outputs:
                            f.write(json.dumps(row) + "\n")
                    n_match = sum(1 for r in final_outputs if r["exact_match"])
                    n_valid = sum(1 for r in final_outputs if r["predicted_valid"])
                    n_fallback = sum(1 for r in final_outputs if r["pass1_fallback"])
                    print(f"  Saved {len(final_outputs)} rows -> {out_name}")
                    print(f"    Exact match: {n_match}/{len(final_outputs)} | "
                          f"Valid: {n_valid}/{len(final_outputs)} | "
                          f"Pass1-fallback: {n_fallback}")

        unload_model()


if __name__ == "__main__":
    main()
