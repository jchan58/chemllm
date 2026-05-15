"""
_retro_core.py — Shared helpers for retrosynthesis scripts.

Imported by:
  - smiles_only.py
  - retrieval_product.py
  - retrieval_scaffold.py
  - retrieval_twopass.py

Contains:
  - MODEL_REGISTRY + model loading/inference (HF + OpenAI)
  - Fingerprint computation (8 fingerprints)
  - Mol/SMILES helpers, canonicalization
  - Output parsing for retrosynthesis predictions

This file is co-located with the four retrosynthesis scripts; each imports
from it via `from _retro_core import ...`.
"""

import gc
import os
import re
import warnings
from concurrent.futures import ThreadPoolExecutor

import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

os.environ["OPENAI_API_KEY"] =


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


_state = {"model": None, "tokenizer": None, "cfg": None, "client": None}


def get_model_short(model_name):
    return model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")


def load_model(model_name):
    cfg = MODEL_REGISTRY.get(model_name)
    if cfg is None:
        raise ValueError(f"Unknown model: {model_name}. Add it to MODEL_REGISTRY.")
    _state["cfg"] = cfg

    if cfg["format"] == "openai":
        from openai import OpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key or api_key.startswith("sk-proj-REPLACE"):
            raise RuntimeError("OPENAI_API_KEY not set or still placeholder.")
        _state["client"] = OpenAI(api_key=api_key)
        _state["model"] = None
        _state["tokenizer"] = None
        print(f"Using OpenAI API: {model_name}")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    trust_remote_code = cfg.get("trust_remote_code", False)
    print(f"Loading tokenizer: {model_name}")
    _state["tokenizer"] = AutoTokenizer.from_pretrained(
        model_name, use_fast=cfg["use_fast"], trust_remote_code=trust_remote_code
    )
    dtype_map = {"auto": "auto", "bfloat16": torch.bfloat16, "float16": torch.float16}
    torch_dtype = dtype_map[cfg["dtype"]]
    print(f"Loading model: {model_name}")
    _state["model"] = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch_dtype, device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    print(f"Model loaded: {model_name}")


def unload_model():
    if _state["model"] is not None:
        del _state["model"]
    if _state["tokenizer"] is not None:
        del _state["tokenizer"]
    _state["model"] = None
    _state["tokenizer"] = None
    _state["client"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Model unloaded and GPU memory cleared.")


def _build_text(system_prompt, user_prompt, fmt):
    tok = _state["tokenizer"]
    if fmt == "qwen":
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}]
        enable_thinking = _state["cfg"].get("thinking", False)
        return tok.apply_chat_template(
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
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    if fmt == "chemdfm":
        return f"[Round 0]\nHuman: {system_prompt}\n\n{user_prompt}\nAssistant:"
    return user_prompt


def _run_inference_batch_hf(system_prompt, user_prompts, max_new_tokens=256):
    fmt = _state["cfg"]["format"]
    tok = _state["tokenizer"]
    mdl = _state["model"]
    texts = [_build_text(system_prompt, up, fmt) for up in user_prompts]
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model_inputs = tok(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=4096
    ).to(mdl.device)
    input_lengths = model_inputs.attention_mask.sum(dim=1)
    with torch.no_grad():
        kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False,
                  "pad_token_id": tok.pad_token_id}
        if fmt == "qwen":
            kwargs.update({"temperature": None, "top_p": None})
        if fmt == "chemllm":
            kwargs["use_cache"] = False
        out = mdl.generate(**model_inputs, **kwargs)
    results = []
    for i, seq in enumerate(out):
        new_tokens = seq[input_lengths[i]:]
        decoded = tok.decode(new_tokens, skip_special_tokens=True).strip()
        if fmt == "chemdfm" and "Assistant:" in decoded:
            decoded = decoded.split("Assistant:", 1)[-1].strip()
        results.append(decoded)
    return results


def _run_inference_openai_single(system_prompt, user_prompt, max_tokens=256):
    api_model = _state["cfg"].get("api_model", "gpt-4o-mini")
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
    response = _state["client"].chat.completions.create(**kwargs)
    return response.choices[0].message.content.strip()


def _run_inference_openai_batch(system_prompt, user_prompts, max_tokens=256):
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(_run_inference_openai_single, system_prompt, up, max_tokens)
                   for up in user_prompts]
        return [f.result() for f in futures]


def run_inference_batch(system_prompt, user_prompts, max_new_tokens=256):
    fmt = _state["cfg"]["format"]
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
    """Parse a single SMILES string into a Mol. Returns None on failure."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        return Chem.MolFromSmiles(smiles.strip())
    except Exception:
        return None


def canonical_smiles(smiles):
    """Canonicalize a single SMILES (not dot-separated). None on failure."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def canonical_reactant_set(reactants_string):
    """
    Convert 'A.B.C' into a sorted tuple of canonical SMILES.
    Returns None if any component is invalid.

    Used for both retrieval input (test/train reactants) and evaluation
    (compare predicted vs ground truth as sets).
    """
    if not isinstance(reactants_string, str) or not reactants_string.strip():
        return None
    parts = [p.strip() for p in reactants_string.split(".") if p.strip()]
    if not parts:
        return None
    canon = []
    for p in parts:
        c = canonical_smiles(p)
        if c is None:
            return None
        canon.append(c)
    return tuple(sorted(canon))


def murcko_scaffold_mol(mol):
    """Return the Bemis-Murcko scaffold as a Mol. May return empty mol for acyclic input."""
    if mol is None:
        return None
    try:
        return MurckoScaffold.GetScaffoldForMol(mol)
    except Exception:
        return None


def fingerprint_for_reactant_string(reactants_string, fp_name):
    """
    For two-pass retrieval: compute a single fingerprint that represents the
    multi-component reactant string.

    Strategy: combine the SMILES with '.' and parse as a single multi-component
    Mol; RDKit fingerprints natively handle this.
    """
    if not isinstance(reactants_string, str) or not reactants_string.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(reactants_string.strip())
        if mol is None:
            return None
        return compute_fingerprint(mol, fp_name)
    except Exception:
        return None


def tanimoto_sim(fp1, fp2):
    if fp1 is None or fp2 is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fp1, fp2))


# =========================
# Output parsing
# =========================
def parse_reactants_zero_shot(model_output):
    """
    Extract reactant SMILES from a zero-shot retrosynthesis response.
    Returns the raw SMILES string (still possibly dot-separated), or None.
    """
    if not model_output:
        return None
    text = model_output.strip()
    text = re.sub(r"```[a-zA-Z]*\n?", "", text)
    text = text.replace("```", "")

    m = re.search(r"(?:Reactants|Reactant)\s*[:=]\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
    if m:
        candidate = m.group(1).strip().strip("`'\" ")
        if candidate:
            return candidate

    for line in text.splitlines():
        line = line.strip().strip("`'\" ")
        if not line:
            continue
        low = line.lower()
        if low.startswith(("reaction product", "product:", "task:", "answer:")):
            continue
        if any(c.isalpha() for c in line) and not line.startswith(("#", "//")):
            return line
    return None


def parse_reactants_cot(model_output):
    """
    Parse a CoT response:
        Reactants: <SMILES>
        Reason: <free text>
    Returns (reactants_string, reasoning).
    """
    if not model_output:
        return None, ""

    text = model_output.strip()
    text = re.sub(r"```[a-zA-Z]*\n?", "", text)
    text = text.replace("```", "")

    reactants = None
    m = re.search(r"(?:Reactants|Reactant)\s*[:=]\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
    if m:
        reactants = m.group(1).strip().strip("`'\" ")

    reasoning = ""
    for tag in ("Reason", "Reasoning", "Explanation", "Because"):
        m = re.search(rf"\b{tag}\s*[:=]\s*(.+?)(?:\n\s*\n|$)", text, re.IGNORECASE | re.DOTALL)
        if m:
            reasoning = m.group(1).strip()
            break

    if reactants is None:
        reactants = parse_reactants_zero_shot(text)
    if not reasoning:
        reasoning = text

    return reactants, reasoning


# =========================
# Shared prompts
# =========================
SYSTEM_PROMPT = (
    "You are an expert chemist. Given the product SMILES, your task is to "
    "predict the reactants SMILES using your experienced chemical "
    "Retrosynthesis knowledge."
)

TASK_INSTRUCTIONS = (
    "Please strictly follow the format, no other information can be "
    "provided. You should only reply with SMILES string notations to "
    "represent the reactants. The output contains the reactants and "
    "reagents which are split by '.'. The reactants smiles must be "
    "valid and chemically reasonable."
)

COT_INSTRUCTIONS = (
    "Given the product SMILES, predict the reactants. Briefly explain your "
    "proposed disconnection.\n\n"
    "Respond in exactly this format, with no other text:\n"
    "Reactants: <SMILES, dot-separated for multiple components>\n"
    "Reason: <one or two sentences explaining the disconnection>"
)


def format_neighbors(neighbors):
    """
    neighbors: list of (product_smiles, reactants_smiles, similarity).
    Returns ICL block in ChemLLMBench format. Similarity not shown.
    """
    blocks = []
    for prod, react, _sim in neighbors:
        blocks.append(f"Reaction Product: {prod}\nReactants: {react}")
    return "\n".join(blocks) if blocks else ""


def build_prompt_zero_shot(test_product, neighbors=None):
    icl = format_neighbors(neighbors) if neighbors else ""
    if icl:
        return (
            f"{TASK_INSTRUCTIONS}\n\n"
            f"{icl}\n"
            f"Reaction Product: {test_product}\n"
            f"Reactants:"
        )
    return (
        f"{TASK_INSTRUCTIONS}\n\n"
        f"Reaction Product: {test_product}\n"
        f"Reactants:"
    )


def build_prompt_cot(test_product, neighbors=None):
    icl = format_neighbors(neighbors) if neighbors else ""
    if icl:
        return (
            f"{COT_INSTRUCTIONS}\n\n"
            f"Examples:\n"
            f"{icl}\n\n"
            f"Now predict for:\n"
            f"Reaction Product: {test_product}\n"
            f"Reactants:"
        )
    return (
        f"{COT_INSTRUCTIONS}\n\n"
        f"Reaction Product: {test_product}\n"
        f"Reactants:"
    )


# =========================
# Data loading
# =========================
def load_train_pool(pickle_path):
    """
    Load USPTO_50.pickle, filter to set=='train', convert Mol objects to SMILES.
    Returns list of dicts with 'product', 'reactants' (both as SMILES strings).
    """
    import pickle
    print(f"Loading train pool from {pickle_path}...")
    with open(pickle_path, "rb") as f:
        df = pickle.load(f)

    train_df = df[df["set"] == "train"]
    print(f"  {len(train_df)} train rows")

    out = []
    n_failed = 0
    for _, row in train_df.iterrows():
        prod_mol = row["products_mol"]
        react_mol = row["reactants_mol"]
        if prod_mol is None or react_mol is None:
            n_failed += 1
            continue
        try:
            prod_smi = Chem.MolToSmiles(prod_mol)
            react_smi = Chem.MolToSmiles(react_mol)
        except Exception:
            n_failed += 1
            continue
        out.append({"product": prod_smi, "reactants": react_smi})
    print(f"  {len(out)} valid train reactions ({n_failed} failed Mol->SMILES)")
    return out


def load_test_csv(csv_path, product_col="products_smiles", reactants_col="reactants_smiles"):
    """Load the 100-row test CSV. Returns list of (idx, product, reactants)."""
    import csv
    out = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            prod = row.get(product_col, "").strip()
            react = row.get(reactants_col, "").strip()
            if not prod or not react:
                continue
            out.append((idx, prod, react))
    print(f"Loaded {len(out)} test reactions from {csv_path}")
    return out


# =========================
# Evaluation helper
# =========================
def is_exact_match(predicted_reactants, true_reactants):
    """
    Check if predicted reactant string matches true reactant string after
    canonicalization. Returns dict with keys:
      - match: bool
      - predicted_canon: canonical sorted tuple or None
      - true_canon: canonical sorted tuple or None
      - predicted_valid: did predicted SMILES parse?
    """
    true_canon = canonical_reactant_set(true_reactants)
    pred_canon = canonical_reactant_set(predicted_reactants) if predicted_reactants else None
    return {
        "match": (pred_canon is not None and true_canon is not None and pred_canon == true_canon),
        "predicted_canon": list(pred_canon) if pred_canon else None,
        "true_canon": list(true_canon) if true_canon else None,
        "predicted_valid": pred_canon is not None,
    }
