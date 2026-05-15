"""
smiles_synonyms.py — BACE baseline with cache + PubChem (full synonyms).

Lookup per SMILES:
    cache hit (useful)  ─► use it
    cache miss / empty  ─► PubChem with exponential backoff on 503/busy
                         ─► save result to cache

Synonyms passed to the model: the FULL PubChem list, deduplicated only.

Cache file (shared with BBBP):
    /home/jchan51/ChemLLM/ChemLLMBench_Dataset/synonyms_cache.json

Env vars:
    OPENAI_API_KEY    — required for OpenAI models

Task: predict BACE-1 inhibition (Yes/No).
"""

import csv
import gc
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import pubchempy as pcp


os.environ["OPENAI_API_KEY"] = 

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


# =========================
# Module-level model state
# =========================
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
            raise RuntimeError(
                "OPENAI_API_KEY not set or still placeholder. "
                "Edit the key at the top of this file."
            )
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
    if cfg["format"] == "galactica":
        _tokenizer.padding_side = "left"

    dtype_map = {"auto": "auto", "bfloat16": torch.bfloat16, "float16": torch.float16}
    torch_dtype = dtype_map[cfg["dtype"]]
    print(f"Loading model: {model_name}")
    _model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map="auto",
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
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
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
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return _tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    if fmt == "chemdfm":
        return f"[Round 0]\nHuman: {system_prompt}\n\n{user_prompt}\nAssistant:"
    if fmt == "galactica":
        return f"{system_prompt}\n\n{user_prompt}\n\nAnswer:"
    return user_prompt


def _run_inference_batch_hf(system_prompt, user_prompts, max_new_tokens=256):
    fmt = _model_cfg["format"]
    texts = [_build_text(system_prompt, up, fmt) for up in user_prompts]

    _tokenizer.padding_side = "left"
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    model_inputs = _tokenizer(
        texts, return_tensors="pt", padding=True, truncation=True, max_length=2048
    ).to(_model.device)
    input_lengths = model_inputs.attention_mask.sum(dim=1)

    with torch.no_grad():
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": _tokenizer.pad_token_id,
        }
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
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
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
        futures = [
            executor.submit(_run_inference_openai_single, system_prompt, up, max_tokens)
            for up in user_prompts
        ]
        return [f.result() for f in futures]


def run_inference_batch(system_prompt, user_prompts, max_new_tokens=256):
    fmt = _model_cfg["format"]
    if fmt == "openai":
        return _run_inference_openai_batch(system_prompt, user_prompts, max_tokens=max_new_tokens)
    return _run_inference_batch_hf(system_prompt, user_prompts, max_new_tokens=max_new_tokens)


# =========================
# Synonyms — cache + PubChem
# =========================
CACHE_PATH = "/home/jchan51/ChemLLM/ChemLLMBench_Dataset/synonyms_cache.json"
PUBCHEM_DELAY = 1.0           # seconds between PubChem requests (under the 5 req/s cap)
PUBCHEM_MAX_RETRIES = 6       # max attempts on transient errors
PUBCHEM_BACKOFF_BASE = 2.0    # initial backoff (doubles each retry: 2, 4, 8, 16, 32, 64)


def _load_cache():
    if os.path.exists(CACHE_PATH):
        try:
            with open(CACHE_PATH, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"[cache load failed: {e}; starting empty]")
    return {}


def _save_cache(cache):
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f)
    os.replace(tmp, CACHE_PATH)


def _entry_is_useful(entry):
    """Has SOMETHING in it — iupac or any synonym."""
    if not entry:
        return False
    if entry.get("iupac_name"):
        return True
    return len(entry.get("synonyms") or []) > 0


def filter_synonyms_for_prompt(synonyms, cap=None):
    """Return all unique synonyms in original order. No content filtering."""
    if not synonyms:
        return []
    seen = set()
    out = []
    for name in synonyms:
        if not isinstance(name, str):
            continue
        name = name.strip()
        key = name.lower()
        if not name or key in seen:
            continue
        seen.add(key)
        out.append(name)
        if cap is not None and len(out) >= cap:
            break
    return out


def fetch_pubchem(smiles, max_retries=PUBCHEM_MAX_RETRIES, base_delay=PUBCHEM_BACKOFF_BASE):
    """
    Look up SMILES in PubChem with exponential backoff on transient errors
    (503 ServerBusy, 504 Timeout, etc.). Returns {cid, iupac_name, synonyms}.

    Transient errors retry: 2s, 4s, 8s, 16s, 32s, 64s
    Permanent errors (NotFound, BadRequest) fail immediately.
    """
    for attempt in range(max_retries):
        try:
            compounds = pcp.get_compounds(smiles, namespace="smiles")
            if not compounds:
                return {"cid": None, "iupac_name": None, "synonyms": []}
            comp = compounds[0]
            return {
                "cid": comp.cid,
                "iupac_name": comp.iupac_name,
                "synonyms": comp.synonyms if comp.synonyms is not None else [],
            }
        except Exception as e:
            msg = str(e).lower()
            etype = type(e).__name__.lower()

            # Permanent errors — don't retry
            if "notfound" in etype or "badrequest" in etype or "404" in msg or "400" in msg:
                return {"cid": None, "iupac_name": None, "synonyms": []}

            # Transient errors — retry with backoff
            is_transient = (
                "busy" in msg or "timeout" in msg or "503" in msg or "504" in msg
                or "server" in msg or "rate" in msg
                or "serverbusy" in etype or "timeout" in etype
            )

            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                kind = "transient" if is_transient else "unknown"
                print(f"  [PubChem {kind} error (attempt {attempt+1}/{max_retries}), "
                      f"retry in {delay:.0f}s: {type(e).__name__}: {str(e)[:80]}]")
                time.sleep(delay)
            else:
                print(f"  [PubChem gave up after {max_retries} attempts for "
                      f"{smiles[:50]!r}: {type(e).__name__}: {e}]")

    return {"cid": None, "iupac_name": None, "synonyms": []}


def format_synonyms_for_prompt(iupac_name, synonyms):
    """IUPAC line + comma-joined deduplicated synonyms."""
    iupac_line = iupac_name if iupac_name else "unavailable"
    cleaned = filter_synonyms_for_prompt(synonyms)
    syn_line = ", ".join(cleaned) if cleaned else "unavailable"
    return iupac_line, syn_line


# =========================
# Yes/No + CoT output parsers
# =========================
def parse_binary_output(model_output):
    if not model_output:
        return None
    cleaned = model_output.strip().lower()
    cleaned = re.sub(r"[\"'`*]", "", cleaned)
    cleaned = cleaned.rstrip(".!?,;:").strip()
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
        m = re.search(rf"\b{tag}\s*[:=]\s*(.+?)(?:\n\s*\n|$)", text, re.IGNORECASE | re.DOTALL)
        if m:
            reason = m.group(1).strip()
            break
    if label is None:
        label = parse_binary_output(text)
    if not reason:
        reason = text
    return label, reason


# =========================
# Task config — BACE-specific
# =========================
DATASET_NAME = "BACE"
BASE_DIR = "/home/jchan51/ChemLLM/ChemLLMBench_Dataset"
TEST_PATH = f"{BASE_DIR}/BACE_test.csv"
SMILES_COL = "mol"           # BACE uses 'mol' for SMILES column
LABEL_COL = "Class"

OUTPUT_DIR = "./syns_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# Prompts — BACE-specific
# =========================
SYSTEM_PROMPT = (
    "You are an expert chemist, your task is to predict the property of "
    "molecule using your experienced chemical property prediction knowledge."
)


def build_user_prompt_zero_shot(smiles, iupac_line, syn_line):
    return (
        "Please strictly follow the format, no other information can be "
        "provided. Given the SMILES string, IUPAC name, and known synonyms of "
        "a molecule, predict the molecular properties of a given chemical "
        "compound based on its structure, by analyzing whether it can "
        "inhibit(Yes) the Beta-site Amyloid Precursor Protein Cleaving Enzyme "
        "1 (BACE1) or cannot inhibit(No) BACE1. Consider factors such as "
        "molecular weight, atom count, bond types, and functional groups in "
        "order to assess the compound's drug-likeness and its potential to "
        "serve as an effective therapeutic agent for Alzheimer's disease, "
        "please answer with only Yes or No.\n\n"
        f"SMILES: {smiles}\n"
        f"IUPAC name: {iupac_line}\n"
        f"Known names: {syn_line}"
    )


def build_user_prompt_cot(smiles, iupac_line, syn_line):
    return (
        "You are predicting whether a molecule inhibits the Beta-site Amyloid "
        "Precursor Protein Cleaving Enzyme 1 (BACE1), a target for Alzheimer's "
        "disease. Use the SMILES, IUPAC name, and known synonyms to reason "
        "about the molecule's structural features (molecular weight, "
        "functional groups, drug-likeness) and whether the named compound "
        "(if any) is documented as a BACE1 inhibitor.\n\n"
        f"SMILES: {smiles}\n"
        f"IUPAC name: {iupac_line}\n"
        f"Known names: {syn_line}\n\n"
        "Respond in exactly this format, with no other text:\n"
        "Answer: Yes or No\n"
        "Reason: <one or two sentences justifying your answer>"
    )


# =========================
# Run config
# =========================
MODELS_TO_RUN = [
    "meta-llama/Llama-3.2-3B-Instruct",
    "Qwen/Qwen3-4B-Instruct-2507",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "AI4Chem/ChemLLM-7B-Chat",
    # "osunlp/LlaSMol-Mistral-7B",
    "OpenDFM/ChemDFM-v1.0-13B",
    # "Qwen/Qwen3-30B-A3B-Thinking-2507",
    "gpt-4o-mini",
    "gpt-5.4-nano",
]

PROMPT_TYPES = ["zero_shot", "cot"]
BATCH_SIZE = 8
TEST_LIMIT = None
MAX_NEW_TOKENS = {"zero_shot": 256, "cot": 512}


def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fetch_synonyms_for_all(valid_examples):
    """Cache → PubChem with backoff → save. Skips PubChem on cache hit."""
    cache = _load_cache()
    print(f"Cache loaded: {len(cache)} existing entries from {CACHE_PATH}")

    unique_smiles = []
    seen = set()
    for _, ex in valid_examples:
        s = ex.get(SMILES_COL, "").strip()
        if s and s not in seen:
            seen.add(s)
            unique_smiles.append(s)

    cache_hits = pubchem_fills = still_empty = 0

    for i, smiles in enumerate(unique_smiles, 1):
        entry = cache.get(smiles)

        if _entry_is_useful(entry):
            cache_hits += 1
        else:
            entry = fetch_pubchem(smiles)
            time.sleep(PUBCHEM_DELAY)
            if _entry_is_useful(entry):
                pubchem_fills += 1
            else:
                still_empty += 1
            cache[smiles] = entry

        if i % 25 == 0 or i == len(unique_smiles):
            _save_cache(cache)
            print(f"  [{i}/{len(unique_smiles)}] "
                  f"cache_hits={cache_hits} pubchem_fills={pubchem_fills} "
                  f"still_empty={still_empty}")

    _save_cache(cache)
    print(f"\nSynonym lookup done.")
    print(f"  cache_hits    : {cache_hits}")
    print(f"  pubchem_fills : {pubchem_fills}")
    print(f"  still_empty   : {still_empty}")

    return {s: cache[s] for s in unique_smiles}


def main():
    test_data = load_csv(TEST_PATH)
    valid_examples = [
        (idx, ex) for idx, ex in enumerate(test_data)
        if ex.get(SMILES_COL, "").strip() and ex.get(LABEL_COL, None) not in (None, "")
    ]
    skipped = len(test_data) - len(valid_examples)
    if TEST_LIMIT is not None:
        valid_examples = valid_examples[:TEST_LIMIT]
        print(f"TEST_LIMIT enabled: using first {len(valid_examples)} valid examples")
    print(f"{DATASET_NAME}: {len(valid_examples)} valid test molecules ({skipped} skipped)")

    syn_data_by_smiles = fetch_synonyms_for_all(valid_examples)

    for model_name in MODELS_TO_RUN:
        print(f"\n{'#' * 60}\nMODEL: {model_name}\n{'#' * 60}")
        model_short = get_model_short(model_name)

        all_done = all(
            os.path.exists(os.path.join(
                OUTPUT_DIR, f"{model_short}_{DATASET_NAME}_smiles_synonyms_{pt}.jsonl"
            )) for pt in PROMPT_TYPES
        )
        if all_done:
            print(f"[SKIP] all outputs exist for {model_name}")
            continue

        load_model(model_name)

        for prompt_type in PROMPT_TYPES:
            out_name = f"{model_short}_{DATASET_NAME}_smiles_synonyms_{prompt_type}.jsonl"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            if os.path.exists(out_path):
                print(f"  [SKIP] {out_name} already exists")
                continue
            print(f"  Prompt: {prompt_type}")

            build_user_prompt = (
                build_user_prompt_cot if prompt_type == "cot"
                else build_user_prompt_zero_shot
            )
            max_new = MAX_NEW_TOKENS[prompt_type]

            batch_meta = []
            for idx, example in valid_examples:
                smiles = example.get(SMILES_COL, "").strip()
                true_label = example.get(LABEL_COL, None)
                syn = syn_data_by_smiles.get(smiles, {"iupac_name": None, "synonyms": []})
                iupac_line, syn_line = format_synonyms_for_prompt(
                    syn.get("iupac_name"), syn.get("synonyms")
                )
                user_prompt = build_user_prompt(smiles, iupac_line, syn_line)
                batch_meta.append((idx, smiles, true_label, syn, user_prompt))

            final_outputs = []
            for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                user_prompts = [b[4] for b in batch]
                model_outputs = run_inference_batch(
                    SYSTEM_PROMPT, user_prompts, max_new_tokens=max_new
                )
                for (idx, smiles, true_label, syn, _), model_output in zip(batch, model_outputs):
                    if prompt_type == "cot":
                        predicted_label, reasoning = parse_cot_output(model_output)
                    else:
                        predicted_label = parse_binary_output(model_output)
                        reasoning = None

                    row = {
                        "id": idx,
                        "smiles": smiles,
                        "true_label": true_label,
                        "iupac_name": syn.get("iupac_name"),
                        "synonyms": syn.get("synonyms") or [],
                        "dataset": DATASET_NAME,
                        "assay": LABEL_COL,
                        "condition": "smiles_synonyms",
                        "prompt_type": prompt_type,
                        "model_output": model_output,
                        "predicted_label": predicted_label,
                    }
                    if prompt_type == "cot":
                        row["reasoning"] = reasoning
                    final_outputs.append(row)
                done = min(batch_start + BATCH_SIZE, len(batch_meta))
                print(f"    {done}/{len(batch_meta)} done")

            with open(out_path, "w", encoding="utf-8") as f:
                for row in final_outputs:
                    f.write(json.dumps(row) + "\n")
            print(f"  Saved {len(final_outputs)} rows -> {out_name}")

        unload_model()


if __name__ == "__main__":
    main()