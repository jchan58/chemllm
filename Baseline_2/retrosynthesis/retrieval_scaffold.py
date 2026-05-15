"""
retrieval_scaffold.py — Retrosynthesis with SCAFFOLD-similarity retrieval.

For each test product, compute its Bemis-Murcko scaffold, then retrieve the k
nearest training reactions whose products have the most similar scaffolds
(Tanimoto over scaffold fingerprints).

Note: acyclic molecules have no scaffold. For those test products, we fall
back to product-side fingerprinting (so they get some retrieval rather than
none); each such row is marked in the JSONL output via `scaffold_fallback: true`.

Sweeps over the same dimensions as retrieval_product.py:
  - 8 fingerprints
  - 3 k-values (1, 3, 5)
  - 2 prompt types (zero_shot, cot)

Output: ./results/{model}_uspto50k_retrieval_scaffold_{fp}_k{k}_{prompt}.jsonl
Resume-skip: existing output files are not overwritten.
"""

import json
import os

from rdkit import Chem

from _retro_core import (
    get_model_short, load_model, unload_model, run_inference_batch,
    FINGERPRINTS, compute_fingerprint, mol_from_smiles, tanimoto_sim,
    murcko_scaffold_mol,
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

OUTPUT_DIR = "/home/jchan51/ChemLLM/GPM/Baseline_2/retrosynthesis/results/scaffold"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONDITION = "retrieval_scaffold"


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


def scaffold_or_product_fp(product_smiles, fp_name):
    """
    Return (fp, used_scaffold_bool).
    Compute fingerprint of the Murcko scaffold of `product_smiles`. If the
    product has no scaffold (acyclic) or scaffold extraction fails, fall back
    to fingerprinting the full product.
    """
    mol = mol_from_smiles(product_smiles)
    if mol is None:
        return None, False
    scaff = murcko_scaffold_mol(mol)
    if scaff is not None:
        try:
            scaff_smi = Chem.MolToSmiles(scaff)
            if scaff_smi and scaff_smi.strip():
                fp = compute_fingerprint(scaff, fp_name)
                if fp is not None:
                    return fp, True
        except Exception:
            pass
    fp = compute_fingerprint(mol, fp_name)
    return fp, False


def retrieve_top_k(query_fp, train_with_fp, k, exclude_product=None):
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

    # Precompute scaffold fingerprints over the whole training pool, per fp_name.
    # Train side: if no scaffold, fall back to product fingerprint (matching test).
    print(f"\nPrecomputing scaffold-fingerprints over {len(FINGERPRINTS)} types...")
    fp_data = {}
    for fp_name in FINGERPRINTS:
        print(f"  Computing scaffold-{fp_name}...", flush=True)
        train_with_fp = []
        n_scaff_used = 0
        for entry in train_pool:
            fp, used_scaff = scaffold_or_product_fp(entry["product"], fp_name)
            if fp is None:
                continue
            train_with_fp.append({
                "product": entry["product"],
                "reactants": entry["reactants"],
                "fp": fp,
                "scaffold_used": used_scaff,
            })
            if used_scaff:
                n_scaff_used += 1
        test_fps = {}  # test_product -> (fp, used_scaffold)
        for _, prod, _ in test_examples:
            if prod in test_fps:
                continue
            test_fps[prod] = scaffold_or_product_fp(prod, fp_name)
        fp_data[fp_name] = {"train": train_with_fp, "test_fps": test_fps}
        n_test_valid = sum(1 for v in test_fps.values() if v[0] is not None)
        n_test_scaff = sum(1 for v in test_fps.values() if v[1])
        print(f"    train: {len(train_with_fp)} entries ({n_scaff_used} scaffold, "
              f"{len(train_with_fp) - n_scaff_used} product-fallback)")
        print(f"    test:  {n_test_valid}/{len(test_fps)} valid, "
              f"{n_test_scaff} used scaffold")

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
                        qfp, used_scaff = test_fps.get(prod, (None, False))
                        neighbors = retrieve_top_k(qfp, train_with_fp, k, exclude_product=prod)
                        up = build_prompt(prod, neighbors=neighbors)
                        batch_meta.append((idx, prod, react, neighbors, up, used_scaff))

                    final_outputs = []
                    for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                        batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                        user_prompts = [b[4] for b in batch]
                        model_outputs = run_inference_batch(
                            SYSTEM_PROMPT, user_prompts, max_new_tokens=max_new
                        )
                        for (idx, prod, react, neighbors, _, used_scaff), mo in zip(batch, model_outputs):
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
                                "scaffold_used": used_scaff,
                                "scaffold_fallback": not used_scaff,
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
