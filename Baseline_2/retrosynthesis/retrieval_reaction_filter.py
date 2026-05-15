"""
retrieval_product_rxnfp_multicand.py — Retrosynthesis with PRODUCT retrieval,
reaction-fingerprint reranking, and multi-candidate answer selection.

Why this file exists:
The previous retrieval_product_rxnfp.py retrieved examples, prompted the LLM once,
and used the single parsed reactant prediction. That means the model only gets one
chance to hit the exact reactant set.

This version keeps the same retrieved examples, but asks the model to generate
multiple candidate reactant sets. The script then automatically chooses the best
candidate using:
  1. validity / parseability,
  2. canonical frequency across candidates,
  3. similarity to retrieved reactants,
  4. similarity between the candidate's implied reaction fingerprint and the
     retrieved examples' reaction fingerprints.

Important:
At test time, the true reactants are unknown, so the reranker never uses the
ground-truth reactants. The ground truth is used only after prediction for
evaluation.

Output:
  ./results/fingerprint_rxn_multicand/{model}_uspto50k_retrieval_product_rxnfp_multicand_{fp}_k{k}_{prompt}.jsonl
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
# Task config
# =========================
DATASET_NAME = "uspto50k"
BASE_DIR = "/home/jchan51/ChemLLM/GPM/Benchmarks/ChemLLMBench/data/retro"
TRAIN_PICKLE = f"{BASE_DIR}/uspto_50.pickle"
TEST_CSV = f"{BASE_DIR}/uspto50k_retro_test.csv"

OUTPUT_DIR = "/home/jchan51/ChemLLM/GPM/Baseline_2/retrosynthesis/results/fingerprint_rxn_multicand"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONDITION = "retrieval_product_rxnfp_multicand"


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

# Larger token budget because we ask for multiple candidates.
MAX_NEW_TOKENS = {"zero_shot": 768, "cot": 1024}

# Retrieval reranking hyperparameters.
CANDIDATE_POOL_SIZE = 25
PRODUCT_SIM_WEIGHT = 0.75

# Multi-candidate generation/reranking hyperparameters.
NUM_LLM_CANDIDATES = 10
FREQ_WEIGHT = 1.00
REACTANT_SIM_WEIGHT = 0.35
RXN_SIM_WEIGHT = 0.35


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
    Retrieve top-k examples using product similarity followed by reaction-fingerprint
    consensus reranking.

    Returns list of:
      (product, reactants, product_sim, rxn_consensus, final_score, rxn_fp)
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
            "reactants_bits": entry.get("reactants_bits", set()),
        })

    scored.sort(key=lambda x: x["product_sim"], reverse=True)
    candidates = scored[:max(candidate_pool_size, k)]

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
            c["rxn_fp"],
            c["reactants_bits"],
        )
        for c in candidates[:k]
    ]


# =========================
# Multi-candidate generation helpers
# =========================
def canonicalize_reactant_set(reactants_smi):
    """
    Canonicalize a dot-separated reactant set. Returns None if invalid.

    This is used only for grouping/reranking candidate predictions. The original
    string is still saved.
    """
    if not reactants_smi:
        return None

    s = str(reactants_smi).strip()
    s = s.replace("`", "").strip()

    # Remove common prefixes if the model included them.
    s = re.sub(r"^(candidate\s*\d+\s*[:\-\)]\s*)", "", s, flags=re.I).strip()
    s = re.sub(r"^(reactants?\s*[:\-\)]\s*)", "", s, flags=re.I).strip()
    s = re.sub(r"^(final\s*answer\s*[:\-\)]\s*)", "", s, flags=re.I).strip()

    # Keep only the first whitespace-separated field if the model added comments.
    # This is conservative, because valid SMILES should not contain spaces.
    s = s.split()[0].strip() if s.split() else s

    parts = [p.strip() for p in s.split(".") if p.strip()]
    if not parts:
        return None

    if Chem is None:
        # Fallback: basic canonicalization by sorting fragments.
        return ".".join(sorted(parts))

    can_parts = []
    for part in parts:
        mol = Chem.MolFromSmiles(part)
        if mol is None:
            return None
        can_parts.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))

    return ".".join(sorted(can_parts))


def build_multicandidate_prompt(base_prompt, prompt_type, num_candidates=NUM_LLM_CANDIDATES):
    """
    Wrap the existing ChemLLMBench-style prompt so the model returns multiple
    candidates in a parsable format.
    """
    if prompt_type == "cot":
        extra = f"""

Now generate {num_candidates} plausible candidate reactant sets for the query product.
Use the retrieved examples to infer likely product-to-reactant transformations.

Format your final answer exactly like this:
Candidate 1: <reactant SMILES>
Candidate 2: <reactant SMILES>
...
Candidate {num_candidates}: <reactant SMILES>

Each candidate should be a dot-separated reactant set if there are multiple reactants.
Do not include anything after the candidate list.
"""
    else:
        extra = f"""

Generate {num_candidates} plausible candidate reactant sets for the query product.
Use this exact format and only output the candidate list:
Candidate 1: <reactant SMILES>
Candidate 2: <reactant SMILES>
...
Candidate {num_candidates}: <reactant SMILES>
"""
    return base_prompt + extra


def extract_candidate_reactants(model_output, prompt_type):
    """
    Extract multiple candidate reactant strings from model output.

    If no candidate list is found, fall back to the existing single-answer parser.
    """
    text = model_output or ""
    candidates = []

    # Preferred format: Candidate 1: ...
    for line in text.splitlines():
        m = re.match(r"^\s*(?:candidate|option|answer)\s*\d+\s*[:\-\)]\s*(.+?)\s*$", line, flags=re.I)
        if m:
            cand = m.group(1).strip()
            if cand:
                candidates.append(cand)

    # Also handle numbered lists: 1. CCO.CN
    if not candidates:
        for line in text.splitlines():
            m = re.match(r"^\s*\d+\s*[\.\:\-\)]\s*(.+?)\s*$", line)
            if m:
                cand = m.group(1).strip()
                if cand:
                    candidates.append(cand)

    # Fallback: existing parser.
    if not candidates:
        if prompt_type == "cot":
            pred, _ = parse_reactants_cot(text)
        else:
            pred = parse_reactants_zero_shot(text)
        if pred:
            candidates.append(pred)

    # Deduplicate while preserving order.
    seen = set()
    uniq = []
    for c in candidates:
        c = c.strip().strip('"').strip("'").strip()
        if c and c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def score_and_select_candidate(raw_candidates, product_smi, neighbors, fp_name):
    """
    Select the best candidate without using the ground truth.

    Score = frequency + reactant similarity to retrieved reactants + reaction-fp
    similarity to retrieved reaction fingerprints.
    """
    if not raw_candidates:
        return None, []

    # Canonicalize and count frequency.
    canon_to_raws = {}
    canon_counts = Counter()
    for raw in raw_candidates:
        canon = canonicalize_reactant_set(raw)
        if canon is None:
            continue
        canon_counts[canon] += 1
        canon_to_raws.setdefault(canon, []).append(raw)

    if not canon_counts:
        return raw_candidates[0], [
            {
                "raw": c,
                "canonical": None,
                "valid": False,
                "frequency": 0,
                "reactant_similarity": 0.0,
                "rxn_similarity": 0.0,
                "score": -1.0,
            }
            for c in raw_candidates
        ]

    neighbor_reactant_bits = [n[6] for n in neighbors if len(n) >= 7]
    neighbor_rxn_bits = [n[5] for n in neighbors if len(n) >= 6]

    scored = []
    max_freq = max(canon_counts.values()) if canon_counts else 1

    for canon, freq in canon_counts.items():
        cand_reactant_bits = compute_reactants_bitset(canon, fp_name)
        cand_rxn_bits = compute_reaction_bitset(product_smi, canon, fp_name)

        reactant_sims = [
            jaccard_bits(cand_reactant_bits, rb)
            for rb in neighbor_reactant_bits
            if rb
        ]
        rxn_sims = [
            jaccard_bits(cand_rxn_bits, xb)
            for xb in neighbor_rxn_bits
            if xb
        ]

        reactant_similarity = sum(reactant_sims) / len(reactant_sims) if reactant_sims else 0.0
        rxn_similarity = sum(rxn_sims) / len(rxn_sims) if rxn_sims else 0.0
        freq_score = freq / max_freq

        score = (
            FREQ_WEIGHT * freq_score
            + REACTANT_SIM_WEIGHT * reactant_similarity
            + RXN_SIM_WEIGHT * rxn_similarity
        )

        scored.append({
            "raw": canon_to_raws[canon][0],
            "canonical": canon,
            "valid": True,
            "frequency": freq,
            "frequency_score": freq_score,
            "reactant_similarity": reactant_similarity,
            "rxn_similarity": rxn_similarity,
            "score": score,
        })

    scored.sort(
        key=lambda x: (
            x["score"],
            x["frequency"],
            x["reactant_similarity"],
            x["rxn_similarity"],
        ),
        reverse=True,
    )

    return scored[0]["canonical"], scored


def main():
    train_pool = load_train_pool(TRAIN_PICKLE)
    test_examples = load_test_csv(TEST_CSV)
    if TEST_LIMIT is not None:
        test_examples = test_examples[:TEST_LIMIT]
    print(f"{DATASET_NAME}: {len(test_examples)} test reactions")

    # Precompute fingerprints for every (fp_name, train_product) and (fp_name, test_product).
    # Also precompute reaction fingerprints and reactant bits for training examples.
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

            reactants_bits = compute_reactants_bitset(reactants, fp_name)
            rxn_fp = compute_reaction_bitset(product, reactants, fp_name)

            train_with_fp.append({
                "product": product,
                "reactants": reactants,
                "fp": fp,
                "rxn_fp": rxn_fp,
                "reactants_bits": reactants_bits,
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
                        f"candidate_pool={CANDIDATE_POOL_SIZE}, alpha={PRODUCT_SIM_WEIGHT}, "
                        f"num_candidates={NUM_LLM_CANDIDATES}"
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
                            for p, r, product_sim, rxn_consensus, final_score, rxn_fp, reactants_bits in neighbors
                        ]

                        base_up = build_prompt(prod, neighbors=prompt_neighbors)
                        up = build_multicandidate_prompt(base_up, prompt_type, NUM_LLM_CANDIDATES)

                        batch_meta.append((idx, prod, react, neighbors, up))

                    final_outputs = []
                    for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                        batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                        user_prompts = [b[4] for b in batch]
                        model_outputs = run_inference_batch(
                            SYSTEM_PROMPT, user_prompts, max_new_tokens=max_new
                        )

                        for (idx, prod, react, neighbors, _), mo in zip(batch, model_outputs):
                            raw_candidates = extract_candidate_reactants(mo, prompt_type)
                            predicted_reactants, candidate_scores = score_and_select_candidate(
                                raw_candidates,
                                prod,
                                neighbors,
                                fp_name,
                            )

                            # If the reranker failed, fall back to the existing single-answer parser.
                            if not predicted_reactants:
                                if prompt_type == "cot":
                                    predicted_reactants, reasoning = parse_reactants_cot(mo)
                                else:
                                    predicted_reactants = parse_reactants_zero_shot(mo)
                                    reasoning = None
                            else:
                                if prompt_type == "cot":
                                    _, reasoning = parse_reactants_cot(mo)
                                else:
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
                                "num_llm_candidates": NUM_LLM_CANDIDATES,
                                "rerank_weights": {
                                    "frequency": FREQ_WEIGHT,
                                    "reactant_similarity": REACTANT_SIM_WEIGHT,
                                    "rxn_similarity": RXN_SIM_WEIGHT,
                                },
                                "retrieved": [
                                    {
                                        "product": p,
                                        "reactants": r,
                                        "product_similarity": product_sim,
                                        "rxn_consensus": rxn_consensus,
                                        "final_score": final_score,
                                    }
                                    for p, r, product_sim, rxn_consensus, final_score, rxn_fp, reactants_bits in neighbors
                                ],
                                "model_output": mo,
                                "raw_candidate_reactants": raw_candidates,
                                "candidate_scores": candidate_scores,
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
