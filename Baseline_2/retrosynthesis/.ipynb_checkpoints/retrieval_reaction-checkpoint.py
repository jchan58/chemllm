"""
retrieval_product_rxnfp.py — Retrosynthesis with PRODUCT retrieval + reaction-fingerprint reranking.

Why this file exists:
The original retrieval_product.py retrieves the k nearest training products by
product fingerprint similarity only. That helps, but retrosynthesis depends on
the transformation, not just whether two products look similar.

Because we do NOT know the true reactants at test time, we cannot compute the
query reaction fingerprint directly. Instead, this script uses a practical proxy:

  1. Retrieve a larger candidate pool by product similarity.
  2. For each retrieved training reaction, compute a reaction fingerprint:
         rxn_fp = product_bits XOR union(reactant_bits)
     This approximates what changed between reactants and product.
  3. Prefer retrieved examples whose reaction fingerprints are consistent with
     other product-similar examples.
  4. Rerank candidates by:
         score = alpha * product_similarity + (1 - alpha) * reaction_consensus

This keeps the method usable without reaction class labels or test-time true
reactants.

Output:
  ./results/fingerprint_retrieval/{model}_uspto50k_retrieval_product_rxnfp_{fp}_k{k}_{prompt}.jsonl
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

OUTPUT_DIR = "/home/jchan51/ChemLLM/GPM/Baseline_2/retrosynthesis/results/fingerprint_rxn_retrieval"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONDITION = "retrieval_product_rxnfp"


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

# Reranking hyperparameters.
# We first retrieve CANDIDATE_POOL_SIZE examples by product similarity, then
# choose the final k using product similarity + reaction-fingerprint consensus.
CANDIDATE_POOL_SIZE = 25
PRODUCT_SIM_WEIGHT = 0.75  # alpha in: alpha * product_sim + (1-alpha) * rxn_consensus


# =========================
# Reaction fingerprint helpers
# =========================
def fp_to_bitset(fp):
    """
    Convert different RDKit fingerprint objects into a Python set of active bits.

    Handles common RDKit fingerprint types:
      - ExplicitBitVect / SparseBitVect: GetOnBits()
      - SparseIntVect-style count fingerprints: GetNonzeroElements().keys()
    """
    if fp is None:
        return set()

    if hasattr(fp, "GetOnBits"):
        return set(int(x) for x in fp.GetOnBits())

    if hasattr(fp, "GetNonzeroElements"):
        return set(int(x) for x in fp.GetNonzeroElements().keys())

    return set()


def jaccard_bits(a, b):
    """Jaccard/Tanimoto similarity between two bit sets."""
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def compute_reactants_bitset(reactants_smi, fp_name):
    """
    Compute the union of fingerprint bits across all reactant molecules.
    Reactant SMILES are usually separated by ".".
    """
    bits = set()
    if not reactants_smi:
        return bits

    for smi in str(reactants_smi).split("."):
        smi = smi.strip()
        if not smi:
            continue
        mol = mol_from_smiles(smi)
        fp = compute_fingerprint(mol, fp_name)
        bits |= fp_to_bitset(fp)

    return bits


def compute_reaction_bitset(product_smi, reactants_smi, fp_name):
    """
    Approximate a reaction fingerprint as the symmetric difference between
    product bits and the union of reactant bits.

    This is a simple transformation fingerprint:
      bits present in product but not reactants + bits present in reactants but not product.
    """
    product_mol = mol_from_smiles(product_smi)
    product_fp = compute_fingerprint(product_mol, fp_name)
    product_bits = fp_to_bitset(product_fp)
    reactant_bits = compute_reactants_bitset(reactants_smi, fp_name)

    if not product_bits and not reactant_bits:
        return set()

    return product_bits ^ reactant_bits


def retrieve_top_k_reaction_rerank(
    query_fp,
    train_with_fp,
    k,
    exclude_product=None,
    candidate_pool_size=CANDIDATE_POOL_SIZE,
    product_sim_weight=PRODUCT_SIM_WEIGHT,
):
    """
    Retrieve top-k examples using product similarity followed by reaction-fingerprint reranking.

    Since the query has no known reactants, we cannot compute a true query reaction fp.
    Instead, among the product-similar candidates, we compute each candidate reaction's
    consensus with the other candidates' reaction fingerprints. Candidates that share
    a common transformation pattern with other product-similar examples are favored.

    Returns list of:
      (product, reactants, product_sim, rxn_consensus, final_score)
    """
    if query_fp is None or not train_with_fp:
        return []

    scored = []
    for entry in train_with_fp:
        if exclude_product and entry["product"] == exclude_product:
            continue
        product_sim = tanimoto_sim(query_fp, entry["fp"])
        scored.append({
            "product": entry["product"],
            "reactants": entry["reactants"],
            "product_sim": product_sim,
            "rxn_fp": entry.get("rxn_fp", set()),
        })

    scored.sort(key=lambda x: x["product_sim"], reverse=True)
    candidates = scored[:max(candidate_pool_size, k)]

    # Reaction-consensus score: average transformation similarity to other
    # product-similar retrieved candidates.
    for i, cand in enumerate(candidates):
        sims = []
        for j, other in enumerate(candidates):
            if i == j:
                continue
            sims.append(jaccard_bits(cand["rxn_fp"], other["rxn_fp"]))
        cand["rxn_consensus"] = sum(sims) / len(sims) if sims else 0.0
        cand["final_score"] = (
            product_sim_weight * cand["product_sim"]
            + (1.0 - product_sim_weight) * cand["rxn_consensus"]
        )

    candidates.sort(key=lambda x: x["final_score"], reverse=True)

    return [
        (
            c["product"],
            c["reactants"],
            c["product_sim"],
            c["rxn_consensus"],
            c["final_score"],
        )
        for c in candidates[:k]
    ]


def main():
    train_pool = load_train_pool(TRAIN_PICKLE)
    test_examples = load_test_csv(TEST_CSV)
    if TEST_LIMIT is not None:
        test_examples = test_examples[:TEST_LIMIT]
    print(f"{DATASET_NAME}: {len(test_examples)} test reactions")

    # Precompute fingerprints for every (fp_name, train_product) and (fp_name, test_product).
    # Also precompute reaction fingerprints for training examples.
    print(f"\nPrecomputing product + reaction fingerprints over {len(FINGERPRINTS)} types...")
    fp_data = {}  # fp_name -> {"train": [...], "test_fps": {product_smi: fp}}
    for fp_name in FINGERPRINTS:
        print(f"  Computing {fp_name}...", flush=True)

        train_with_fp = []
        for entry in train_pool:
            product = entry["product"]
            reactants = entry["reactants"]

            mol = mol_from_smiles(product)
            fp = compute_fingerprint(mol, fp_name)
            if fp is None:
                continue

            rxn_fp = compute_reaction_bitset(product, reactants, fp_name)

            train_with_fp.append({
                "product": product,
                "reactants": reactants,
                "fp": fp,
                "rxn_fp": rxn_fp,
            })

        test_fps = {}
        for _, prod, _ in test_examples:
            if prod in test_fps:
                continue
            mol = mol_from_smiles(prod)
            test_fps[prod] = compute_fingerprint(mol, fp_name)

        fp_data[fp_name] = {"train": train_with_fp, "test_fps": test_fps}
        n_test_valid = sum(1 for v in test_fps.values() if v is not None)
        n_rxn_valid = sum(1 for e in train_with_fp if e["rxn_fp"])
        print(
            f"    train={len(train_with_fp)}, "
            f"train_rxn_fp={n_rxn_valid}, "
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
                        f"candidate_pool={CANDIDATE_POOL_SIZE}, alpha={PRODUCT_SIM_WEIGHT}"
                    )

                    batch_meta = []
                    for idx, prod, react in test_examples:
                        qfp = test_fps.get(prod)
                        neighbors = retrieve_top_k_reaction_rerank(
                            qfp,
                            train_with_fp,
                            k,
                            exclude_product=prod,
                        )

                        # build_prompt expects neighbors as (product, reactants, similarity).
                        # We pass the final reranking score as the displayed similarity.
                        prompt_neighbors = [
                            (p, r, final_score)
                            for p, r, product_sim, rxn_consensus, final_score in neighbors
                        ]
                        up = build_prompt(prod, neighbors=prompt_neighbors)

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
                                "candidate_pool_size": CANDIDATE_POOL_SIZE,
                                "product_sim_weight": PRODUCT_SIM_WEIGHT,
                                "retrieved": [
                                    {
                                        "product": p,
                                        "reactants": r,
                                        "product_similarity": product_sim,
                                        "rxn_consensus": rxn_consensus,
                                        "final_score": final_score,
                                    }
                                    for p, r, product_sim, rxn_consensus, final_score in neighbors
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
                    print(
                        f"    Exact match: {n_match}/{len(final_outputs)} | "
                        f"Valid SMILES: {n_valid}/{len(final_outputs)}"
                    )

        unload_model()


if __name__ == "__main__":
    main()
