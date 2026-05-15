"""
smiles_only.py — Retrosynthesis baseline with no in-context examples.

For each test product, prompt the LLM with just the product SMILES and ask
for reactants. No retrieval, no augmentation.

Output: ./results/{model}_uspto50k_smiles_only_{prompt_type}.jsonl
Resume-skip: existing output files are not overwritten.
"""

import json
import os

from _retro_core import (
    MODEL_REGISTRY, get_model_short, load_model, unload_model,
    run_inference_batch,
    SYSTEM_PROMPT, build_prompt_zero_shot, build_prompt_cot,
    parse_reactants_zero_shot, parse_reactants_cot,
    is_exact_match,
    load_test_csv,
)


# =========================
# Task config
# =========================
DATASET_NAME = "uspto50k"
BASE_DIR = "/home/jchan51/ChemLLM/GPM/Benchmarks/ChemLLMBench/data/retro"
TEST_CSV = f"{BASE_DIR}/uspto50k_retro_test.csv"

OUTPUT_DIR = "/home/jchan51/ChemLLM/GPM/Baseline_2/retrosynthesis/results/baseline"
os.makedirs(OUTPUT_DIR, exist_ok=True)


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

PROMPT_TYPES = ["zero_shot", "cot"]
BATCH_SIZE = 8
TEST_LIMIT = None
MAX_NEW_TOKENS = {"zero_shot": 256, "cot": 512}


def main():
    test_examples = load_test_csv(TEST_CSV)
    if TEST_LIMIT is not None:
        test_examples = test_examples[:TEST_LIMIT]
    print(f"{DATASET_NAME}: {len(test_examples)} test reactions")

    for model_name in MODELS_TO_RUN:
        print(f"\n{'#' * 60}\nMODEL: {model_name}\n{'#' * 60}")
        model_short = get_model_short(model_name)

        all_done = all(
            os.path.exists(os.path.join(
                OUTPUT_DIR, f"{model_short}_{DATASET_NAME}_smiles_only_{pt}.jsonl"
            )) for pt in PROMPT_TYPES
        )
        if all_done:
            print(f"[SKIP] all outputs exist for {model_name}")
            continue

        load_model(model_name)

        for prompt_type in PROMPT_TYPES:
            out_name = f"{model_short}_{DATASET_NAME}_smiles_only_{prompt_type}.jsonl"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            if os.path.exists(out_path):
                print(f"  [SKIP] {out_name}")
                continue
            print(f"  Prompt: {prompt_type}")

            build_prompt = build_prompt_cot if prompt_type == "cot" else build_prompt_zero_shot
            max_new = MAX_NEW_TOKENS[prompt_type]

            batch_meta = []
            for idx, prod, react in test_examples:
                up = build_prompt(prod, neighbors=None)
                batch_meta.append((idx, prod, react, up))

            final_outputs = []
            for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                user_prompts = [b[3] for b in batch]
                model_outputs = run_inference_batch(
                    SYSTEM_PROMPT, user_prompts, max_new_tokens=max_new
                )
                for (idx, prod, react, _), mo in zip(batch, model_outputs):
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
                        "condition": "smiles_only",
                        "prompt_type": prompt_type,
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
            print(f"  Exact match: {n_match}/{len(final_outputs)} | "
                  f"Valid SMILES: {n_valid}/{len(final_outputs)}")

        unload_model()


if __name__ == "__main__":
    main()
