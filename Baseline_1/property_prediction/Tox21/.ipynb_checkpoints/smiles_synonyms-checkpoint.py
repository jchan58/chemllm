"""
smiles_synonyms.py — Tox21 baseline with cache + PubChem (full synonyms).

Lookup per SMILES:
    cache hit (useful)  ─► use it
    cache miss / empty  ─► PubChem with exponential backoff on 503/busy
                         ─► save result to cache

Synonyms passed to the model: the FULL PubChem list, deduplicated only.

Cache file (shared with BBBP, BACE, ClinTox, HIV):
    /home/jchan51/ChemLLM/ChemLLMBench_Dataset/synonyms_cache.json

Multi-assay: a single prompt asks for predictions across all 12 Tox21 endpoints.
Results are split into 12 JSONL files per model+prompt_type, one per assay.

Env vars:
    OPENAI_API_KEY    — required for OpenAI models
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
# Tox21 assay list and parser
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
    # Fallback: anything before the first assay line
    for assay in TOX21_ASSAYS:
        pos = re.search(rf"\b{re.escape(assay)}\s*[:=]", text)
        if pos:
            head = text[:pos.start()].strip()
            return head
    return ""


# =========================
# Task config — Tox21-specific
# =========================
DATASET_NAME = "Tox21"
BASE_DIR = "/home/jchan51/ChemLLM/ChemLLMBench_Dataset"
TEST_PATH = f"{BASE_DIR}/Tox21_test.csv"
SMILES_COL = "smiles"

OUTPUT_DIR = "./syns_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# Prompts — Tox21-specific (multi-assay)
# =========================
SYSTEM_PROMPT = (
    "You are an expert chemist. Given the reactants SMILES, your task is to "
    "predict property of molecules using your experienced chemical Property "
    "Prediction knowledge."
)


def build_user_prompt_zero_shot(smiles, iupac_line, syn_line):
    assay_list_str = ", ".join(TOX21_ASSAYS)
    return (
        "Please strictly follow the format, no other information can be "
        "provided. Given the SMILES string, IUPAC name, and known synonyms of "
        "a molecule, the task focuses on predicting whether the compound is "
        f"active (Yes) or inactive (No) in each of 12 Tox21 toxicity assays: "
        f"{assay_list_str}. Answer with one line per assay in the format "
        '"AssayName: Yes" or "AssayName: No", listing all 12 assays.\n\n'
        f"SMILES: {smiles}\n"
        f"IUPAC name: {iupac_line}\n"
        f"Known names: {syn_line}"
    )


def build_user_prompt_cot(smiles, iupac_line, syn_line):
    assay_list_str = ", ".join(TOX21_ASSAYS)
    return (
        "You are predicting whether a molecule is active or inactive in each "
        f"of 12 Tox21 toxicity assays: {assay_list_str}. Use the SMILES, "
        "IUPAC name, and known synonyms to reason about structural features "
        "and any known toxicological properties of the named compound.\n\n"
        f"SMILES: {smiles}\n"
        f"IUPAC name: {iupac_line}\n"
        f"Known names: {syn_line}\n\n"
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
    # "osunlp/LlaSMol-Mistral-7B",
    # "OpenDFM/ChemDFM-v1.0-13B",
    # "Qwen/Qwen3-30B-A3B-Thinking-2507",
    "gpt-4o-mini",
    "gpt-5.4-nano",
]

PROMPT_TYPES = ["zero_shot", "cot"]
BATCH_SIZE = 8
TEST_LIMIT = None
MAX_NEW_TOKENS = {"zero_shot": 512, "cot": 1024}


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
    valid_examples = []
    for idx, ex in enumerate(test_data):
        if not ex.get(SMILES_COL, "").strip():
            continue
        has_any_label = any(ex.get(a, None) not in (None, "") for a in TOX21_ASSAYS)
        if has_any_label:
            valid_examples.append((idx, ex))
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
                OUTPUT_DIR,
                f"{model_short}_{DATASET_NAME}_{a.replace('-', '_')}_smiles_synonyms_{pt}.jsonl"
            ))
            for pt in PROMPT_TYPES
            for a in TOX21_ASSAYS
        )
        if all_done:
            print(f"[SKIP] all 12 assay files exist for {model_name}")
            continue

        load_model(model_name)

        for prompt_type in PROMPT_TYPES:
            # Per-prompt-type skip
            this_pt_done = all(
                os.path.exists(os.path.join(
                    OUTPUT_DIR,
                    f"{model_short}_{DATASET_NAME}_{a.replace('-', '_')}_smiles_synonyms_{prompt_type}.jsonl"
                ))
                for a in TOX21_ASSAYS
            )
            if this_pt_done:
                print(f"  [SKIP] all 12 assay files exist for {model_name}/{prompt_type}")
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
                syn = syn_data_by_smiles.get(
                    smiles, {"iupac_name": None, "synonyms": []}
                )
                iupac_line, syn_line = format_synonyms_for_prompt(
                    syn.get("iupac_name"), syn.get("synonyms")
                )
                user_prompt = build_user_prompt(smiles, iupac_line, syn_line)
                batch_meta.append((idx, smiles, example, syn, user_prompt))

            assay_outputs = {a: [] for a in TOX21_ASSAYS}

            for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                user_prompts = [b[4] for b in batch]
                model_outputs = run_inference_batch(
                    SYSTEM_PROMPT, user_prompts, max_new_tokens=max_new
                )

                for (idx, smiles, example, syn, _), model_output in zip(batch, model_outputs):
                    predictions = parse_tox21_output(model_output)
                    reasoning = parse_tox21_reasoning(model_output) if prompt_type == "cot" else None

                    for assay in TOX21_ASSAYS:
                        true_label = example.get(assay, None)
                        if true_label is None or true_label == "":
                            continue
                        predicted_label = predictions.get(assay, None)
                        row = {
                            "id": idx,
                            "smiles": smiles,
                            "true_label": true_label,
                            "iupac_name": syn.get("iupac_name"),
                            "synonyms": syn.get("synonyms") or [],
                            "dataset": DATASET_NAME,
                            "assay": assay,
                            "condition": "smiles_synonyms",
                            "prompt_type": prompt_type,
                            "model_output": model_output,
                            "predicted_label": predicted_label,
                        }
                        if prompt_type == "cot":
                            row["reasoning"] = reasoning
                        assay_outputs[assay].append(row)

                done = min(batch_start + BATCH_SIZE, len(batch_meta))
                print(f"    {done}/{len(batch_meta)} done")

            for assay in TOX21_ASSAYS:
                assay_slug = assay.replace("-", "_")
                out_name = f"{model_short}_{DATASET_NAME}_{assay_slug}_smiles_synonyms_{prompt_type}.jsonl"
                out_path = os.path.join(OUTPUT_DIR, out_name)
                with open(out_path, "w", encoding="utf-8") as f:
                    for row in assay_outputs[assay]:
                        f.write(json.dumps(row) + "\n")
                print(f"  Saved {len(assay_outputs[assay])} rows -> {out_name}")

        unload_model()


if __name__ == "__main__":
    main()