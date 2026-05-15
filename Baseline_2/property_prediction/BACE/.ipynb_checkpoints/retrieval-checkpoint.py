"""
retrieval.py — BACE retrieval-augmented LLM prediction.

For each test molecule, retrieves k nearest neighbors from the training set
using Tanimoto similarity on a chosen molecular fingerprint, then prompts the
LLM with the retrieved examples as in-context demonstrations.

Sweeps over:
  - 8 fingerprints: MACCS, ECFP2/4/6, FCFP4, AtomPair, TopologicalTorsion,
                    RDKit (Daylight-style path-based)
  - 3 k-values: 1, 3, 5
  - 2 prompt types: zero_shot, cot

Output: ./results/{model}_{task}_retrieval_{fp}_k{k}_{prompt_type}.jsonl
Resume-skip: existing output files are not overwritten.

Self-contained — no external `shared/` module required.
"""

import csv
import gc
import json
import os
import re
import warnings
from concurrent.futures import ThreadPoolExecutor

import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


# =========================
# OpenAI API key (inline)
# WARNING: ROTATE THIS KEY.
# =========================
os.environ["OPENAI_API_KEY"] = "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"

# =========================
# Model registry
# =========================
MODEL_REGISTRY = {
    "meta-llama/Llama-3.2-3B-Instruct":     {"format": "chat",    "dtype": "auto",     "use_fast": True},
    "Qwen/Qwen3-4B-Instruct-2507":          {"format": "qwen",    "dtype": "auto",     "use_fast": True},
    "mistralai/Mistral-7B-Instruct-v0.3":   {"format": "chat",    "dtype": "auto",     "use_fast": True},
    "AI4Chem/ChemLLM-7B-Chat":              {"format": "chemllm", "dtype": "float16",  "use_fast": False, "trust_remote_code": True},
    "OpenDFM/ChemDFM-v1.0-13B":             {"format": "chemdfm", "dtype": "auto",     "use_fast": False},
    "gpt-4o-mini":                          {"format": "openai", "api_model": "gpt-4o-mini"},
    "gpt-5.4-nano":                         {"format": "openai", "api_model": "gpt-5.4-nano"},
}


_model = None
_tokenizer = None
_model_cfg = None
_openai_client = None


def get_model_short(model_name):
    return model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")


def load_model(model_name):
    global _model, _tokenizer, _model_cfg, _openai_client

    cfg = MODEL_REGISTRY.get(model_name)
    if cfg is None:
        raise ValueError(f"Unknown model: {model_name}. Add it to MODEL_REGISTRY.")
    _model_cfg = cfg

    if cfg["format"] == "openai":
        from openai import OpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key or api_key.startswith("sk-proj-REPLACE"):
            raise RuntimeError("OPENAI_API_KEY not set or still placeholder.")
        _openai_client = OpenAI(api_key=api_key)
        _model = None
        _tokenizer = None
        print(f"Using OpenAI API: {model_name}")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    trust_remote_code = cfg.get("trust_remote_code", False)
    print(f"Loading tokenizer: {model_name}")
    _tokenizer = AutoTokenizer.from_pretrained(
        model_name, use_fast=cfg["use_fast"], trust_remote_code=trust_remote_code
    )
    dtype_map = {"auto": "auto", "bfloat16": torch.bfloat16, "float16": torch.float16}
    torch_dtype = dtype_map[cfg["dtype"]]
    print(f"Loading model: {model_name}")
    _model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch_dtype, device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    print(f"Model loaded: {model_name}")


def unload_model():
    global _model, _tokenizer, _openai_client
    if _model is not None:
        del _model
    if _tokenizer is not None:
        del _tokenizer
    _model = None
    _tokenizer = None
    _openai_client = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Model unloaded and GPU memory cleared.")


def _build_text(system_prompt, user_prompt, fmt):
    if fmt == "qwen":
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}]
        enable_thinking = _model_cfg.get("thinking", False)
        return _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    if fmt == "chemllm":
        return (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    if fmt == "chat":
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}]
        return _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    if fmt == "chemdfm":
        return f"[Round 0]\nHuman: {system_prompt}\n\n{user_prompt}\nAssistant:"
    return user_prompt


def _run_inference_batch_hf(system_prompt, user_prompts, max_new_tokens=256):
    fmt = _model_cfg["format"]
    texts = [_build_text(system_prompt, up, fmt) for up in user_prompts]
    _tokenizer.padding_side = "left"
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    model_inputs = _tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=4096
    ).to(_model.device)
    input_lengths = model_inputs.attention_mask.sum(dim=1)
    with torch.no_grad():
        kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False,
                  "pad_token_id": _tokenizer.pad_token_id}
        if fmt == "qwen":
            kwargs.update({"temperature": None, "top_p": None})
        if fmt == "chemllm":
            kwargs["use_cache"] = False
        out = _model.generate(**model_inputs, **kwargs)
    results = []
    for i, seq in enumerate(out):
        new_tokens = seq[input_lengths[i]:]
        decoded = _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if fmt == "chemdfm" and "Assistant:" in decoded:
            decoded = decoded.split("Assistant:", 1)[-1].strip()
        results.append(decoded)
    return results


def _run_inference_openai_single(system_prompt, user_prompt, max_tokens=256):
    api_model = _model_cfg.get("api_model", "gpt-4o-mini")
    is_gpt5 = api_model.startswith("gpt-5")
    kwargs = {
        "model": api_model,
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user", "content": user_prompt}],
    }
    if is_gpt5:
        kwargs["max_completion_tokens"] = max_tokens
    else:
        kwargs["max_tokens"] = max_tokens
        kwargs["temperature"] = 0
    response = _openai_client.chat.completions.create(**kwargs)
    return response.choices[0].message.content.strip()


def _run_inference_openai_batch(system_prompt, user_prompts, max_tokens=256):
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_run_inference_openai_single, system_prompt, up, max_tokens)
                   for up in user_prompts]
        return [f.result() for f in futures]


def run_inference_batch(system_prompt, user_prompts, max_new_tokens=256):
    fmt = _model_cfg["format"]
    if fmt == "openai":
        return _run_inference_openai_batch(system_prompt, user_prompts, max_tokens=max_new_tokens)
    return _run_inference_batch_hf(system_prompt, user_prompts, max_new_tokens=max_new_tokens)


# =========================
# Fingerprints
# =========================
FINGERPRINTS = ["maccs", "ecfp2", "ecfp4", "ecfp6", "fcfp4",
                "atompair", "torsion", "rdkit"]


def compute_fingerprint(mol, fp_name):
    """Compute one fingerprint for an RDKit mol. Returns None on failure."""
    if mol is None:
        return None
    try:
        if fp_name == "maccs":
            return MACCSkeys.GenMACCSKeys(mol)
        if fp_name == "ecfp2":
            return rdFingerprintGenerator.GetMorganGenerator(
                radius=1, fpSize=2048).GetFingerprint(mol)
        if fp_name == "ecfp4":
            return rdFingerprintGenerator.GetMorganGenerator(
                radius=2, fpSize=2048).GetFingerprint(mol)
        if fp_name == "ecfp6":
            return rdFingerprintGenerator.GetMorganGenerator(
                radius=3, fpSize=2048).GetFingerprint(mol)
        if fp_name == "fcfp4":
            inv_gen = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
            return rdFingerprintGenerator.GetMorganGenerator(
                radius=2, fpSize=2048, atomInvariantsGenerator=inv_gen
            ).GetFingerprint(mol)
        if fp_name == "atompair":
            return rdFingerprintGenerator.GetAtomPairGenerator(
                fpSize=2048).GetFingerprint(mol)
        if fp_name == "torsion":
            return rdFingerprintGenerator.GetTopologicalTorsionGenerator(
                fpSize=2048).GetFingerprint(mol)
        if fp_name == "rdkit":
            return rdFingerprintGenerator.GetRDKitFPGenerator(
                fpSize=2048).GetFingerprint(mol)
    except Exception:
        return None
    return None


def mol_from_smiles(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        return Chem.MolFromSmiles(smiles.strip())
    except Exception:
        return None


def tanimoto_sim(fp1, fp2):
    if fp1 is None or fp2 is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fp1, fp2))


# =========================
# Yes/No + CoT output parsers
# =========================
def parse_binary_output(model_output):
    if not model_output:
        return None
    cleaned = model_output.strip().lower()
    cleaned = re.sub(r"[\"'`*]", "", cleaned).rstrip(".!?,;:").strip()
    if not cleaned:
        return None
    tokens = cleaned.split()
    if tokens:
        first = tokens[0].rstrip(".!?,;:")
        if first in {"yes", "y", "1", "true", "positive"}:
            return "1"
        if first in {"no", "n", "0", "false", "negative"}:
            return "0"
    has_yes = re.search(r"\byes\b", cleaned) is not None
    has_no = re.search(r"\bno\b", cleaned) is not None
    if has_yes and not has_no:
        return "1"
    if has_no and not has_yes:
        return "0"
    if has_yes and has_no:
        yes_pos = re.search(r"\byes\b", cleaned).start()
        no_pos = re.search(r"\bno\b", cleaned).start()
        return "1" if yes_pos < no_pos else "0"
    if re.search(r"\b1\b", cleaned):
        return "1"
    if re.search(r"\b0\b", cleaned):
        return "0"
    return None


def parse_cot_output(model_output):
    if not model_output:
        return None, ""
    text = model_output.strip()
    ans_match = re.search(r"\bAnswer\s*[:=]\s*([A-Za-z01]+)", text, re.IGNORECASE)
    label = parse_binary_output(ans_match.group(1)) if ans_match else None
    reason = ""
    for tag in ("Reason", "Reasoning", "Because", "Explanation"):
        m = re.search(rf"\b{tag}\s*[:=]\s*(.+?)(?:\n\s*\n|$)", text,
                      re.IGNORECASE | re.DOTALL)
        if m:
            reason = m.group(1).strip()
            break
    if label is None:
        label = parse_binary_output(text)
    if not reason:
        reason = text
    return label, reason


# =========================
# Task config — BACE
# =========================
DATASET_NAME = "BACE"
BASE_DIR = "/home/jchan51/ChemLLM/ChemLLMBench_Dataset"
TRAIN_PATH = f"{BASE_DIR}/BACE_train.csv"
TEST_PATH = f"{BASE_DIR}/BACE_test.csv"
SMILES_COL = "mol"     # BACE uses 'mol' for SMILES
LABEL_COL = "Class"

OUTPUT_DIR = "./results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# Prompts
# =========================
SYSTEM_PROMPT = (
    "You are an expert chemist, your task is to predict the property of "
    "molecule using your experienced chemical property prediction knowledge."
)


def label_to_yes_no(label):
    s = str(label).strip().lower()
    if s in {"1", "1.0", "yes", "y", "true", "positive", "active"}:
        return "Yes"
    if s in {"0", "0.0", "no", "n", "false", "negative", "inactive"}:
        return "No"
    return None


def format_neighbors(neighbors):
    lines = []
    for i, (smi, lab, _sim) in enumerate(neighbors, 1):
        yn = label_to_yes_no(lab)
        if yn is None:
            continue
        lines.append(f"{i}. SMILES: {smi}, label: {yn}")
    return "\n".join(lines) if lines else "(no valid neighbors retrieved)"


def build_user_prompt_zero_shot(smiles, neighbors):
    return (
        "Please strictly follow the format, no other information can be "
        "provided. Given the SMILES string of a molecule and a few similar "
        "molecules with known labels, predict whether the query compound can "
        "inhibit(Yes) the Beta-site Amyloid Precursor Protein Cleaving Enzyme "
        "1 (BACE1) or cannot inhibit(No) BACE1. Consider molecular weight, "
        "atom count, bond types, and functional groups in order to assess "
        "drug-likeness and potential as a therapeutic agent for Alzheimer's "
        "disease. Please answer with only Yes or No.\n\n"
        f"Query SMILES: {smiles}\n\n"
        f"Similar molecules:\n{format_neighbors(neighbors)}"
    )


def build_user_prompt_cot(smiles, neighbors):
    return (
        "You are predicting whether a molecule inhibits the Beta-site Amyloid "
        "Precursor Protein Cleaving Enzyme 1 (BACE1). Use the query SMILES "
        "and the similar molecules with known labels to reason about the "
        "molecule's structural features, drug-likeness, and physicochemical "
        "properties relevant to enzyme binding.\n\n"
        f"Query SMILES: {smiles}\n\n"
        f"Similar molecules:\n{format_neighbors(neighbors)}\n\n"
        "Respond in exactly this format, with no other text:\n"
        "Answer: Yes or No\n"
        "Reason: <one or two sentences justifying your answer>"
    )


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
    # "gpt-5.4-nano",
]

K_VALUES = [1, 3, 5]
PROMPT_TYPES = ["zero_shot", "cot"]
BATCH_SIZE = 8
TEST_LIMIT = None
MAX_NEW_TOKENS = {"zero_shot": 256, "cot": 512}


def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_train_index(train_data):
    """Parse train SMILES + labels into list of {smiles, label, mol}."""
    out = []
    for row in train_data:
        smi = row.get(SMILES_COL, "").strip()
        lab = row.get(LABEL_COL, None)
        if not smi or lab in (None, ""):
            continue
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        out.append({"smiles": smi, "label": lab, "mol": mol})
    return out


def compute_train_fingerprints(train_index, fp_name):
    """Add 'fp' field for the given fingerprint name. Skips train entries that fail."""
    valid = []
    for entry in train_index:
        fp = compute_fingerprint(entry["mol"], fp_name)
        if fp is None:
            continue
        valid.append({"smiles": entry["smiles"], "label": entry["label"], "fp": fp})
    return valid


def retrieve_top_k(query_fp, train_with_fp, k, exclude_smiles=None):
    """Return top-k (smiles, label, similarity) by Tanimoto similarity."""
    if query_fp is None or not train_with_fp:
        return []
    scored = []
    for entry in train_with_fp:
        if exclude_smiles and entry["smiles"] == exclude_smiles:
            continue
        sim = tanimoto_sim(query_fp, entry["fp"])
        scored.append((entry["smiles"], entry["label"], sim))
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:k]


def main():
    train_data = load_csv(TRAIN_PATH)
    test_data = load_csv(TEST_PATH)

    print(f"Loaded {len(train_data)} train, {len(test_data)} test rows")
    print("Parsing training SMILES...")
    train_index = build_train_index(train_data)
    print(f"  {len(train_index)} valid training molecules")

    valid_examples = []
    for idx, ex in enumerate(test_data):
        smi = ex.get(SMILES_COL, "").strip()
        lab = ex.get(LABEL_COL, None)
        if not smi or lab in (None, ""):
            continue
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        valid_examples.append((idx, ex, smi, lab, mol))

    if TEST_LIMIT is not None:
        valid_examples = valid_examples[:TEST_LIMIT]
    print(f"{DATASET_NAME}: {len(valid_examples)} valid test molecules")

    # Precompute fingerprints per fp_name: cache to avoid recomputing per (k, prompt, model)
    print(f"\nPrecomputing fingerprints over {len(FINGERPRINTS)} types...")
    fp_data = {}  # fp_name -> {"train": [...], "test_fps": {test_smiles: fp}}
    for fp_name in FINGERPRINTS:
        print(f"  Computing {fp_name}...", end=" ", flush=True)
        train_with_fp = compute_train_fingerprints(train_index, fp_name)
        test_fps = {}
        for _, _, smi, _, mol in valid_examples:
            if smi in test_fps:
                continue
            test_fps[smi] = compute_fingerprint(mol, fp_name)
        fp_data[fp_name] = {"train": train_with_fp, "test_fps": test_fps}
        print(f"train={len(train_with_fp)}, test={sum(1 for v in test_fps.values() if v is not None)}")

    # Loop: model -> prompt_type -> fp -> k
    for model_name in MODELS_TO_RUN:
        print(f"\n{'#' * 60}\nMODEL: {model_name}\n{'#' * 60}")
        model_short = get_model_short(model_name)

        all_done = all(
            os.path.exists(os.path.join(
                OUTPUT_DIR,
                f"{model_short}_{DATASET_NAME}_retrieval_{fp}_k{k}_{pt}.jsonl"
            )) for fp in FINGERPRINTS for k in K_VALUES for pt in PROMPT_TYPES
        )
        if all_done:
            print(f"[SKIP] all outputs exist for {model_name}")
            continue

        load_model(model_name)

        for prompt_type in PROMPT_TYPES:
            build_user_prompt = (
                build_user_prompt_cot if prompt_type == "cot"
                else build_user_prompt_zero_shot
            )
            max_new = MAX_NEW_TOKENS[prompt_type]

            for fp_name in FINGERPRINTS:
                train_with_fp = fp_data[fp_name]["train"]
                test_fps = fp_data[fp_name]["test_fps"]

                for k in K_VALUES:
                    out_name = f"{model_short}_{DATASET_NAME}_retrieval_{fp_name}_k{k}_{prompt_type}.jsonl"
                    out_path = os.path.join(OUTPUT_DIR, out_name)
                    if os.path.exists(out_path):
                        print(f"  [SKIP] {out_name}")
                        continue
                    print(f"  Running fp={fp_name}, k={k}, prompt={prompt_type}")

                    batch_meta = []
                    for idx, _, smi, lab, _ in valid_examples:
                        qfp = test_fps.get(smi)
                        neighbors = retrieve_top_k(qfp, train_with_fp, k, exclude_smiles=smi)
                        up = build_user_prompt(smi, neighbors)
                        batch_meta.append((idx, smi, lab, neighbors, up))

                    final_outputs = []
                    for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                        batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                        user_prompts = [b[4] for b in batch]
                        model_outputs = run_inference_batch(
                            SYSTEM_PROMPT, user_prompts, max_new_tokens=max_new
                        )
                        for (idx, smi, lab, neighbors, _), mo in zip(batch, model_outputs):
                            if prompt_type == "cot":
                                predicted_label, reasoning = parse_cot_output(mo)
                            else:
                                predicted_label = parse_binary_output(mo)
                                reasoning = None
                            row = {
                                "id": idx,
                                "smiles": smi,
                                "true_label": lab,
                                "dataset": DATASET_NAME,
                                "assay": LABEL_COL,
                                "condition": "retrieval",
                                "fingerprint": fp_name,
                                "k": k,
                                "prompt_type": prompt_type,
                                "retrieved": [
                                    {"smiles": s, "label": l, "similarity": sim}
                                    for s, l, sim in neighbors
                                ],
                                "model_output": mo,
                                "predicted_label": predicted_label,
                            }
                            if prompt_type == "cot":
                                row["reasoning"] = reasoning
                            final_outputs.append(row)
                        done = min(batch_start + BATCH_SIZE, len(batch_meta))
                        if done % 32 == 0 or done == len(batch_meta):
                            print(f"    {done}/{len(batch_meta)}")

                    with open(out_path, "w", encoding="utf-8") as f:
                        for row in final_outputs:
                            f.write(json.dumps(row) + "\n")
                    print(f"  Saved {len(final_outputs)} rows -> {out_name}")

        unload_model()


if __name__ == "__main__":
    main()
