"""
retrieval.py — Tox21 retrieval-augmented LLM prediction with per-assay retrieval.

For each test molecule, for each of the 12 Tox21 assays, retrieves the k nearest
neighbors *from training molecules that have that specific assay labeled*. Each
assay therefore gets its own set of in-context examples. All 12 assays' retrievals
are packed into a single prompt and the LLM is asked to predict all 12 in one
response. Output is then split into 12 per-assay JSONL files.

Sweeps over:
  - 8 fingerprints: MACCS, ECFP2/4/6, FCFP4, AtomPair, TopologicalTorsion,
                    RDKit (Daylight-style path-based)
  - 3 k-values: 1, 3, 5
  - 2 prompt types: zero_shot, cot

Output: ./results/{model}_Tox21_{assay_slug}_retrieval_{fp}_k{k}_{prompt_type}.jsonl
Resume-skip: a (fp, k, prompt) combo is skipped if all 12 assay files for it exist.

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
    "Qwen/Qwen3-30B-A3B-Thinking-2507":     {"format": "qwen",    "dtype": "bfloat16", "use_fast": True, "thinking": True},
    "AI4Chem/ChemLLM-7B-Chat":              {"format": "chemllm", "dtype": "float16",  "use_fast": False, "trust_remote_code": True},
    "osunlp/LlaSMol-Mistral-7B":            {"format": "chat",    "dtype": "auto",     "use_fast": True},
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


def _run_inference_batch_hf(system_prompt, user_prompts, max_new_tokens=1024):
    fmt = _model_cfg["format"]
    texts = [_build_text(system_prompt, up, fmt) for up in user_prompts]
    _tokenizer.padding_side = "left"
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    # Larger context window for Tox21: 12 assays' worth of retrievals + 12-line output
    model_inputs = _tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=8192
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


def _run_inference_openai_single(system_prompt, user_prompt, max_tokens=1024):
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


def _run_inference_openai_batch(system_prompt, user_prompts, max_tokens=1024):
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_run_inference_openai_single, system_prompt, up, max_tokens)
                   for up in user_prompts]
        return [f.result() for f in futures]


def run_inference_batch(system_prompt, user_prompts, max_new_tokens=1024):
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
# Tox21 multi-assay output parsing
# =========================
TOX21_ASSAYS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]


def parse_tox21_output(model_output):
    """Parse `AssayName: Yes/No` lines into a dict {assay: '1'|'0'}."""
    if not model_output:
        return {}
    result = {}
    text = model_output.strip()
    sorted_assays = sorted(TOX21_ASSAYS, key=len, reverse=True)
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        for assay in sorted_assays:
            if assay in result:
                continue
            pattern = (
                rf"\b{re.escape(assay)}\b\s*[:=\-\u2013\u2014]\s*"
                r"(yes|no|y|n|1|0|true|false|positive|negative|active|inactive)\b"
            )
            m = re.search(pattern, line, re.IGNORECASE)
            if m:
                val = m.group(1).lower()
                if val in {"yes", "y", "1", "true", "positive", "active"}:
                    result[assay] = "1"
                elif val in {"no", "n", "0", "false", "negative", "inactive"}:
                    result[assay] = "0"
                break
    # Second pass: search whole text for any assays still missing
    for assay in sorted_assays:
        if assay in result:
            continue
        pattern = (
            rf"\b{re.escape(assay)}\b\s*[:=\-\u2013\u2014]\s*"
            r"(yes|no|y|n|1|0|true|false|positive|negative|active|inactive)\b"
        )
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            val = m.group(1).lower()
            if val in {"yes", "y", "1", "true", "positive", "active"}:
                result[assay] = "1"
            elif val in {"no", "n", "0", "false", "negative", "inactive"}:
                result[assay] = "0"
    return result


def parse_tox21_reasoning(model_output):
    """Extract the 'Reasoning:' block from a CoT response, if present."""
    if not model_output:
        return ""
    text = model_output.strip()
    m = re.search(
        r"\bReasoning\s*[:=]\s*(.+?)(?=\n\s*(?:NR-|SR-|Predictions|Answers|Assays?\s*:)|$)",
        text, re.IGNORECASE | re.DOTALL,
    )
    if m:
        return m.group(1).strip()
    for assay in TOX21_ASSAYS:
        pos = re.search(rf"\b{re.escape(assay)}\s*[:=]", text)
        if pos:
            return text[:pos.start()].strip()
    return ""


# =========================
# Task config — Tox21
# =========================
DATASET_NAME = "Tox21"
BASE_DIR = "/home/jchan51/ChemLLM/ChemLLMBench_Dataset"
TRAIN_PATH = f"{BASE_DIR}/Tox21_train.csv"
TEST_PATH = f"{BASE_DIR}/Tox21_test.csv"
SMILES_COL = "smiles"

OUTPUT_DIR = "./results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# Prompts
# =========================
SYSTEM_PROMPT = (
    "You are an expert chemist. Given the reactants SMILES, your task is to "
    "predict property of molecules using your experienced chemical Property "
    "Prediction knowledge."
)


def label_to_yes_no(label):
    s = str(label).strip().lower()
    if s in {"1", "1.0", "yes", "y", "true", "positive", "active"}:
        return "Yes"
    if s in {"0", "0.0", "no", "n", "false", "negative", "inactive"}:
        return "No"
    return None


def format_neighbors_per_assay(per_assay_neighbors):
    """
    per_assay_neighbors: dict {assay: [(smiles, label, similarity), ...]}
    Returns a multi-block string, one block per assay.
    """
    blocks = []
    for assay in TOX21_ASSAYS:
        neighbors = per_assay_neighbors.get(assay, [])
        if not neighbors:
            blocks.append(f"For {assay} — (no similar molecules with this assay labeled)")
            continue
        lines = [f"For {assay} — similar molecules with {assay} labeled:"]
        for i, (smi, lab, _sim) in enumerate(neighbors, 1):
            yn = label_to_yes_no(lab)
            if yn is None:
                continue
            lines.append(f"  {i}. SMILES: {smi}, {assay}: {yn}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_user_prompt_zero_shot(smiles, per_assay_neighbors):
    assay_list_str = ", ".join(TOX21_ASSAYS)
    return (
        "Please strictly follow the format, no other information can be "
        "provided. Given the SMILES string of a molecule and similar molecules "
        "with known labels for each of 12 Tox21 toxicity assays, predict "
        f"whether the query is active (Yes) or inactive (No) in each assay: "
        f"{assay_list_str}.\n\n"
        f"Query SMILES: {smiles}\n\n"
        f"{format_neighbors_per_assay(per_assay_neighbors)}\n\n"
        'Answer with one line per assay in the format "AssayName: Yes" or '
        '"AssayName: No", listing all 12 assays.'
    )


def build_user_prompt_cot(smiles, per_assay_neighbors):
    assay_list_str = ", ".join(TOX21_ASSAYS)
    return (
        "You are predicting whether a molecule is active or inactive in each "
        f"of 12 Tox21 toxicity assays: {assay_list_str}. Use the query SMILES "
        "and the assay-specific similar molecules below to reason about each "
        "endpoint.\n\n"
        f"Query SMILES: {smiles}\n\n"
        f"{format_neighbors_per_assay(per_assay_neighbors)}\n\n"
        "Respond in exactly this format, with no other text:\n"
        "Reasoning: <one to three sentences summarizing your overall "
        "reasoning across the 12 assays>\n"
        "NR-AR: Yes or No\n"
        "NR-AR-LBD: Yes or No\n"
        "NR-AhR: Yes or No\n"
        "NR-Aromatase: Yes or No\n"
        "NR-ER: Yes or No\n"
        "NR-ER-LBD: Yes or No\n"
        "NR-PPAR-gamma: Yes or No\n"
        "SR-ARE: Yes or No\n"
        "SR-ATAD5: Yes or No\n"
        "SR-HSE: Yes or No\n"
        "SR-MMP: Yes or No\n"
        "SR-p53: Yes or No"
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
BATCH_SIZE = 4   # smaller because prompts are larger
TEST_LIMIT = None
MAX_NEW_TOKENS = {"zero_shot": 512, "cot": 1024}


def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_train_pool_per_assay(train_data):
    """
    For each assay, build a list of training molecules that have that assay labeled.
    Returns dict: {assay: [(smiles, label, mol), ...]}.
    """
    pools = {a: [] for a in TOX21_ASSAYS}
    for row in train_data:
        smi = row.get(SMILES_COL, "").strip()
        if not smi:
            continue
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        for assay in TOX21_ASSAYS:
            lab = row.get(assay, None)
            if lab in (None, ""):
                continue
            pools[assay].append({"smiles": smi, "label": lab, "mol": mol})
    return pools


def compute_pool_fingerprints(pool, fp_name):
    """For a per-assay pool of molecules, compute fp_name for each entry."""
    valid = []
    for entry in pool:
        fp = compute_fingerprint(entry["mol"], fp_name)
        if fp is None:
            continue
        valid.append({"smiles": entry["smiles"], "label": entry["label"], "fp": fp})
    return valid


def retrieve_top_k(query_fp, pool_with_fp, k, exclude_smiles=None):
    if query_fp is None or not pool_with_fp:
        return []
    scored = []
    for entry in pool_with_fp:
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
    print("Building per-assay training pools...")
    train_pools = build_train_pool_per_assay(train_data)
    for assay in TOX21_ASSAYS:
        print(f"  {assay}: {len(train_pools[assay])} labeled training molecules")

    # Valid test examples: must have at least one assay labeled + parseable SMILES
    valid_examples = []
    for idx, ex in enumerate(test_data):
        smi = ex.get(SMILES_COL, "").strip()
        if not smi:
            continue
        has_any = any(ex.get(a, None) not in (None, "") for a in TOX21_ASSAYS)
        if not has_any:
            continue
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        valid_examples.append((idx, ex, smi, mol))

    if TEST_LIMIT is not None:
        valid_examples = valid_examples[:TEST_LIMIT]
    print(f"{DATASET_NAME}: {len(valid_examples)} valid test molecules")

    # Precompute fingerprints for each (assay-pool, fp_name) combo + test_fps
    print(f"\nPrecomputing fingerprints over {len(FINGERPRINTS)} types...")
    fp_data = {}  # fp_name -> {"pools": {assay: [...]}, "test_fps": {smiles: fp}}
    for fp_name in FINGERPRINTS:
        print(f"  Computing {fp_name}...", flush=True)
        pools_with_fp = {}
        for assay in TOX21_ASSAYS:
            pools_with_fp[assay] = compute_pool_fingerprints(train_pools[assay], fp_name)
        test_fps = {}
        for _, _, smi, mol in valid_examples:
            if smi in test_fps:
                continue
            test_fps[smi] = compute_fingerprint(mol, fp_name)
        fp_data[fp_name] = {"pools": pools_with_fp, "test_fps": test_fps}
        sizes = ", ".join(f"{a[:5]}={len(pools_with_fp[a])}" for a in TOX21_ASSAYS[:3])
        print(f"    pool sizes ({sizes}, ...), test={len(test_fps)}")

    for model_name in MODELS_TO_RUN:
        print(f"\n{'#' * 60}\nMODEL: {model_name}\n{'#' * 60}")
        model_short = get_model_short(model_name)

        # Check: a (fp, k, prompt) combo is done only if ALL 12 assay files exist
        def combo_done(fp_name, k, pt):
            return all(
                os.path.exists(os.path.join(
                    OUTPUT_DIR,
                    f"{model_short}_{DATASET_NAME}_{a.replace('-', '_')}"
                    f"_retrieval_{fp_name}_k{k}_{pt}.jsonl"
                )) for a in TOX21_ASSAYS
            )

        all_done = all(combo_done(fp, k, pt)
                       for fp in FINGERPRINTS for k in K_VALUES for pt in PROMPT_TYPES)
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
                pools_with_fp = fp_data[fp_name]["pools"]
                test_fps = fp_data[fp_name]["test_fps"]

                for k in K_VALUES:
                    if combo_done(fp_name, k, prompt_type):
                        print(f"  [SKIP] fp={fp_name}, k={k}, prompt={prompt_type} "
                              f"(all 12 assay files exist)")
                        continue
                    print(f"  Running fp={fp_name}, k={k}, prompt={prompt_type}")

                    # Build all prompts (one per molecule, packs all 12 assays' retrievals)
                    batch_meta = []
                    for idx, example, smi, _ in valid_examples:
                        qfp = test_fps.get(smi)
                        per_assay_neighbors = {}
                        for assay in TOX21_ASSAYS:
                            per_assay_neighbors[assay] = retrieve_top_k(
                                qfp, pools_with_fp[assay], k, exclude_smiles=smi
                            )
                        up = build_user_prompt(smi, per_assay_neighbors)
                        batch_meta.append((idx, smi, example, per_assay_neighbors, up))

                    # Collect per-assay outputs
                    assay_outputs = {a: [] for a in TOX21_ASSAYS}
                    for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                        batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                        user_prompts = [b[4] for b in batch]
                        model_outputs = run_inference_batch(
                            SYSTEM_PROMPT, user_prompts, max_new_tokens=max_new
                        )
                        for (idx, smi, example, per_assay_neighbors, _), mo in zip(batch, model_outputs):
                            predictions = parse_tox21_output(mo)
                            reasoning = parse_tox21_reasoning(mo) if prompt_type == "cot" else None
                            for assay in TOX21_ASSAYS:
                                true_label = example.get(assay, None)
                                if true_label is None or true_label == "":
                                    continue
                                predicted_label = predictions.get(assay, None)
                                row = {
                                    "id": idx,
                                    "smiles": smi,
                                    "true_label": true_label,
                                    "dataset": DATASET_NAME,
                                    "assay": assay,
                                    "condition": "retrieval",
                                    "fingerprint": fp_name,
                                    "k": k,
                                    "prompt_type": prompt_type,
                                    "retrieved": [
                                        {"smiles": s, "label": l, "similarity": sim}
                                        for s, l, sim in per_assay_neighbors.get(assay, [])
                                    ],
                                    "model_output": mo,
                                    "predicted_label": predicted_label,
                                }
                                if prompt_type == "cot":
                                    row["reasoning"] = reasoning
                                assay_outputs[assay].append(row)
                        done = min(batch_start + BATCH_SIZE, len(batch_meta))
                        if done % 16 == 0 or done == len(batch_meta):
                            print(f"    {done}/{len(batch_meta)}")

                    # Save 12 per-assay files
                    for assay in TOX21_ASSAYS:
                        assay_slug = assay.replace("-", "_")
                        out_name = (
                            f"{model_short}_{DATASET_NAME}_{assay_slug}"
                            f"_retrieval_{fp_name}_k{k}_{prompt_type}.jsonl"
                        )
                        out_path = os.path.join(OUTPUT_DIR, out_name)
                        with open(out_path, "w", encoding="utf-8") as f:
                            for row in assay_outputs[assay]:
                                f.write(json.dumps(row) + "\n")
                        print(f"  Saved {len(assay_outputs[assay])} rows -> {out_name}")

        unload_model()


if __name__ == "__main__":
    main()
