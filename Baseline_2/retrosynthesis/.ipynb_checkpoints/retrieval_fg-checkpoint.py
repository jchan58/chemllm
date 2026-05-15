"""
retrieval_product.py — Retrosynthesis with PRODUCT-similarity retrieval + STRATEGIC CoT v2.

v2 prompt fixes targeted at the dominant failure modes observed on USPTO-50k
with gpt-4o-mini (0/100 Exact@1 in v1 diagnostic):
  - Retrieval-anchoring: if retrieved neighbor similarity >= 0.85, the prompt
    instructs the model to MIRROR the neighbor's disconnection pattern rather
    than reason from scratch. (v1 failure: model reasons from scratch even when
    a near-identical template is available.)
  - FGI awareness: explicit branch for single-reactant functional group
    interconversions (alcohol -> aldehyde, nitro -> amine, ester hydrolysis,
    Boc deprotection, etc.). v1 failed on these because the 4-step "two
    synthons" framing forces invention of a second reactant.
  - Atom conservation: the prompt requires predicted reactants to preserve all
    heavy atoms of the product except those at the disconnection site, blocking
    "acetic acid + N,N-diethylamine" placeholder answers.
  - Token cap bumped 1024 -> 1536 to fit longer reasoning without truncation.

Same retrieval logic as before. Sweeps over:
  - 8 fingerprints (MACCS, ECFP2/4/6, FCFP4, AtomPair, TopologicalTorsion, RDKit)
  - 3 k-values (1, 3, 5)
  - 2 prompt types (zero_shot, cot)

Output: ./results/{model}_uspto50k_retrieval_product_{fp}_k{k}_{prompt}.jsonl
Resume-skip: existing output files are not overwritten.
"""

import json
import os
import re

from rdkit import Chem
from rdkit.Chem import Fragments

from _retro_core import (
    get_model_short, load_model, unload_model, run_inference_batch,
    FINGERPRINTS, compute_fingerprint, mol_from_smiles, tanimoto_sim,
    SYSTEM_PROMPT, build_prompt_zero_shot,
    parse_reactants_zero_shot, parse_reactants_cot as _fallback_parse_cot,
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

OUTPUT_DIR = "/home/jchan51/ChemLLM/GPM/Baseline_2/retrosynthesis/results/fingerprint_retrieval_new"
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
PROMPT_TYPES = ["cot"]
# PROMPT_TYPES = ["zero_shot", "cot"]
BATCH_SIZE = 8
TEST_LIMIT = None
# CoT bumped from 1024 -> 1536: v1 had truncation crashes on ~2-3% of cases
# (e.g. ids 44, 97) where the model entered degenerate repetition late in the
# reasoning chain. The bump gives headroom; runaway repetition is still
# possible but rare enough that we don't add explicit detection here.
MAX_NEW_TOKENS = {"zero_shot": 256, "cot": 1536}


# =========================
# Functional group extraction (RDKit Fragments)
# =========================
_FG_FUNCS = {
    "amide":            Fragments.fr_amide,
    "ester":            Fragments.fr_ester,
    "ether":            Fragments.fr_ether,
    "ketone":           Fragments.fr_ketone,
    "aldehyde":         Fragments.fr_aldehyde,
    "carboxylic_acid":  Fragments.fr_COO,
    "aliphatic_OH":     Fragments.fr_Al_OH,
    "aromatic_OH":      Fragments.fr_Ar_OH,
    "amine_primary":    Fragments.fr_NH2,
    "amine_secondary":  Fragments.fr_NH1,
    "amine_tertiary":   Fragments.fr_NH0,
    "nitrile":          Fragments.fr_nitrile,
    "alkyl_halide":     Fragments.fr_alkyl_halide,
    "halogen":          Fragments.fr_halogen,
    "sulfonamide":      Fragments.fr_sulfonamd,
    "nitro":            Fragments.fr_nitro,
    "imine":            Fragments.fr_Imine,
    "phenol":           Fragments.fr_phenol,
}


def get_functional_group_summary(smiles):
    """Return a short, human-readable description of FGs + ring/aromatic stats."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return "(could not parse molecule)"

    groups = []
    for name, func in _FG_FUNCS.items():
        try:
            n = func(mol)
            if n > 0:
                groups.append(f"{name}={n}" if n > 1 else name)
        except Exception:
            continue

    try:
        n_rings = mol.GetRingInfo().NumRings()
        n_aromatic = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
        n_heavy = mol.GetNumHeavyAtoms()
        stats = f"rings={n_rings}, aromatic_atoms={n_aromatic}, heavy_atoms={n_heavy}"
    except Exception:
        stats = ""

    if groups and stats:
        return f"{', '.join(groups)} | {stats}"
    if groups:
        return ", ".join(groups)
    return stats or "(no notable groups)"


# =========================
# Strategic 4-step CoT prompt (v2)
# =========================
# Similarity threshold above which we instruct the model to MIRROR the
# retrieved neighbor's disconnection rather than reason from scratch.
HIGH_SIM_THRESHOLD = 0.85


def _format_neighbor_block(neighbors):
    """Format the retrieved (product, reactants, sim) tuples for the prompt."""
    if not neighbors:
        return "(no similar reactions retrieved)"
    lines = []
    for i, (prod, react, sim) in enumerate(neighbors, 1):
        lines.append(
            f"  {i}. Product:   {prod}\n"
            f"     Reactants: {react}\n"
            f"     Similarity: {sim:.3f}"
        )
    return "\n".join(lines)


def build_prompt_cot_strategic(product, neighbors=None):
    """
    v2 strategic-CoT prompt. Three anchored behaviors:
      A. Retrieval mirroring (when top-1 sim >= HIGH_SIM_THRESHOLD)
      B. FGI branch (single-reactant transformations)
      C. Atom conservation (no placeholder reactants)

    Output format: <ANSWER>reactant1.reactant2</ANSWER> or <ANSWER>reactant</ANSWER>
    """
    fg_info = get_functional_group_summary(product)
    neighbors = neighbors or []
    neighbor_block = _format_neighbor_block(neighbors)

    top_sim = neighbors[0][2] if neighbors else 0.0
    high_sim_template = top_sim >= HIGH_SIM_THRESHOLD

    # (A) Retrieval-anchoring block. Front-loaded so the model encounters it
    # before any 4-step framing that would otherwise lead it to reason from
    # scratch. Empirically the model treats retrieved examples as flavor text
    # unless the instruction is explicit and conditional on similarity.
    if high_sim_template:
        top_prod, top_react, _ = neighbors[0]
        retrieval_rule = (
            "RETRIEVAL ANCHOR — IMPORTANT:\n"
            f"The most similar training reaction has similarity {top_sim:.3f} "
            f"(>= {HIGH_SIM_THRESHOLD:.2f}), which is high. Treat it as a near-template:\n"
            f"  Template product:   {top_prod}\n"
            f"  Template reactants: {top_react}\n"
            "Your predicted reactants should mirror the template's disconnection "
            "pattern (same reaction type, same bond broken in the analogous "
            "position). Substitute the substituents from your query product "
            "into the template's reactant skeleton — do NOT invent a new "
            "disconnection. If the template's reactants and your query product "
            "differ only in substituents, your reactants should differ from the "
            "template's reactants only in the corresponding substituents.\n\n"
        )
    else:
        retrieval_rule = (
            "RETRIEVAL GUIDANCE:\n"
            f"The most similar training reaction has similarity {top_sim:.3f}, "
            "which is moderate. Use the retrieved examples as hints about what "
            "disconnection types are common for products like this, but you may "
            "need to reason beyond them.\n\n"
        ) if neighbors else ""

    return (
        "You are predicting the reactants that produce a given product molecule "
        "(single-step retrosynthesis).\n\n"
        f"Product SMILES: {product}\n"
        f"Product features: {fg_info}\n\n"
        "Similar reactions from the training set:\n"
        f"{neighbor_block}\n\n"
        f"{retrieval_rule}"
        "FGI CHECK (do this FIRST):\n"
        "Before considering bond disconnections, check whether the product is "
        "one functional-group transformation away from a SINGLE starting "
        "material. Common cases where the answer is ONE reactant, not two:\n"
        "  - Aldehyde/ketone in product  <-  primary/secondary alcohol (oxidation)\n"
        "  - Carboxylic acid in product  <-  aldehyde or primary alcohol (oxidation)\n"
        "  - Primary amine on aromatic ring  <-  nitro group on aromatic ring (reduction)\n"
        "  - Carboxylic acid  <-  methyl/ethyl/tert-butyl ester (hydrolysis)\n"
        "  - Free amine  <-  Boc/Cbz/Fmoc-protected amine (deprotection)\n"
        "  - Alcohol  <-  silyl ether (TBS/TBDPS/TMS deprotection)\n"
        "  - Oxime (C=N-OH)  <-  aldehyde or ketone + hydroxylamine (this is "
        "actually TWO reactants, but the carbonyl precursor is the main one)\n"
        "If the retrieved neighbor shows a one-reactant transformation of this "
        "type and your query product fits the same pattern, give ONE reactant "
        "(no second component, no period in the SMILES).\n\n"
        "Otherwise, reason through these four steps:\n\n"
        "Step 1 — Product analysis:\n"
        "Briefly describe the key functional groups and any notable substructures. "
        "Consider which bonds were likely formed in the forward reaction.\n\n"
        "Step 2 — Candidate substructures for bond formation:\n"
        "Identify 1-3 substructures that look like they were created in the "
        "forward step (e.g., amide bond, ester, biaryl C-C, sulfonamide, ether "
        "linkage, C-N bond from amine + halide, urea from isocyanate + amine, "
        "Suzuki/Stille coupling, SNAr, etc.). DO NOT default to amide "
        "disconnection just because a C(=O)N is present in the molecule — many "
        "amides are already present in the starting material and were not formed "
        "in this step.\n\n"
        "Step 3 — Strategic bond disconnection:\n"
        "Pick the single most likely bond to break. State the bond type and the "
        "two resulting synthons (abstract fragments).\n\n"
        "Step 4 — Synthetic equivalents (CRITICAL — atom conservation):\n"
        "For each synthon, write the actual reactant SMILES. Two hard rules:\n"
        "  (i) The union of heavy atoms in your reactants must contain ALL the "
        "heavy atoms of the product, except for atoms that leave with a leaving "
        "group at the disconnection site (e.g., a Cl from an acyl chloride, an "
        "OH from a carboxylic acid, an N2 from an azide). If the product has 30 "
        "heavy atoms and you write two reactants with 8 heavy atoms total, you "
        "are wrong — you have stripped away most of the molecule.\n"
        "  (ii) Do NOT substitute generic placeholder molecules. Wrong example: "
        "for an aryl amide product, writing 'acetic acid . aniline' loses the "
        "aryl substituents. Right: keep every substituent of the aryl group from "
        "the product attached to the carboxylic acid synthon, and keep every "
        "substituent of the N group from the product attached to the amine "
        "synthon. The retrieved examples show you exactly what level of detail "
        "to preserve.\n\n"
        "After reasoning, give your final answer on its own line in EXACTLY this format:\n"
        "<ANSWER>reactant1_SMILES.reactant2_SMILES</ANSWER>\n\n"
        "If there is only one reactant (FGI case), write <ANSWER>reactant_SMILES</ANSWER>. "
        "Do not include reagents, solvents, or catalysts — only the reactant(s) "
        "that contribute atoms to the product."
    )


# =========================
# Parser for the strategic CoT output
# =========================
_ANSWER_RE = re.compile(r"<ANSWER>(.*?)</ANSWER>", re.IGNORECASE | re.DOTALL)


def parse_reactants_strategic_cot(model_output):
    """
    Returns (predicted_reactants_str, reasoning_text).
    Prefers <ANSWER>...</ANSWER> tags; falls back to the original parser.
    """
    if not model_output:
        return None, ""

    m = _ANSWER_RE.search(model_output)
    if m:
        predicted = m.group(1).strip()
        reasoning = model_output[:m.start()].strip()
        # Clean up obvious wrappers/quotes
        predicted = predicted.strip("`\"' \n\t").strip()
        if not predicted:
            return None, reasoning
        return predicted, reasoning

    # Fallback: use the imported parser from _retro_core
    return _fallback_parse_cot(model_output)


# =========================
# Retrieval
# =========================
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
            # NEW: pick the strategic CoT for cot, zero-shot stays as the baseline
            if prompt_type == "cot":
                build_prompt = build_prompt_cot_strategic
                parse_fn = parse_reactants_strategic_cot
            else:
                build_prompt = build_prompt_zero_shot
                parse_fn = None  # zero_shot uses parse_reactants_zero_shot directly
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
                                predicted_reactants, reasoning = parse_fn(mo)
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