"""
retrieval_product.py — Retrosynthesis with PRODUCT-similarity retrieval.

For each test product, retrieve the k nearest training products by Tanimoto
similarity on the chosen fingerprint, then show the LLM the corresponding
(retrieved_product, retrieved_reactants) pairs as in-context examples.

This matches ChemLLMBench's "Scaffold" strategy (which, despite the name, uses
full-molecule fingerprint similarity, not Murcko scaffolds). Extended with 8
fingerprints instead of just ECFP4.

Sweeps over:
  - 8 fingerprints (MACCS, ECFP2/4/6, FCFP4, AtomPair, TopologicalTorsion, RDKit)
  - 3 k-values (1, 3, 5)
  - 2 prompt types (zero_shot, cot)

Output: ./results/{model}_uspto50k_retrieval_product_{fp}_k{k}_{prompt}.jsonl
Resume-skip: existing output files are not overwritten.
"""

import json
import os

from _retro_core import (
    get_model_short, load_model, unload_model, run_inference_batch,
    FINGERPRINTS, compute_fingerprint, mol_from_smiles, tanimoto_sim,
    SYSTEM_PROMPT, build_prompt_zero_shot, build_prompt_cot,
    parse_reactants_zero_shot, parse_reactants_cot,
    is_exact_match,
    load_train_pool, load_test_csv,
)


# =========================
# Task config
# =========================
DATASET_NAME = "uspto50k"
BASE_DIR = "/home/jchan51/ChemLLM/GPM/Benchmarks/ChemLLMBench/data/retro"
TRAIN_PICKLE = f"{BASE_DIR}/uspto_50.pickle"
TEST_CSV = f"{BASE_DIR}/uspto50k_retro_test.csv"

OUTPUT_DIR = "/home/jchan51/ChemLLM/GPM/Baseline_2/retrosynthesis/results/fingerprint_retrieval"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONDITION = "retrieval_product"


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


def retrieve_top_k(query_fp, train_with_fp, k, exclude_product=None):
    """Top-k training rows by Tanimoto similarity. Returns list of (product, reactants, sim)."""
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

    # Precompute fingerprints for every (fp_name, train_product) and (fp_name, test_product)
    print(f"\nPrecomputing fingerprints over {len(FINGERPRINTS)} types...")
    fp_data = {}  # fp_name -> {"train": [...], "test_fps": {product_smi: fp}}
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
                    print(f"  Running fp={fp_name}, k={k}, prompt={prompt_type}")

                    batch_meta = []
                    for idx, prod, react in test_examples:
                        qfp = test_fps.get(prod)
                        neighbors = retrieve_top_k(qfp, train_with_fp, k, exclude_product=prod)
                        up = build_prompt(prod, neighbors=neighbors)
                        batch_meta.append((idx, prod, react, neighbors, up))

                    final_outputs = []
                    for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                        batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                        user_prompts = [b[4] for b in batch]
                        model_outputs = run_inference_batch(
                            SYSTEM_PROMPT, user_prompts, max_new_tokens=max_new
                        )
                        for (idx, prod, react, neighbors, _), mo in zip(batch, model_outputs):
                            if prompt_type == "cot":
                                predicted_reactants, reasoning = parse_reactants_cot(mo)
                            else:
                                predicted_reactants = parse_reactants_zero_shot(mo)
                                reasoning = None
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
                                "retrieved": [
                                    {"product": p, "reactants": r, "similarity": s}
                                    for p, r, s in neighbors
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
                    print(f"  Saved {len(final_outputs)} rows -> {out_name}")
                    print(f"    Exact match: {n_match}/{len(final_outputs)} | "
                          f"Valid SMILES: {n_valid}/{len(final_outputs)}")

        unload_model()


if __name__ == "__main__":
    main()
