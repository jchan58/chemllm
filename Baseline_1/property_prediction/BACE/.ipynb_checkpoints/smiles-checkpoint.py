"""
smiles.py — BACE baseline (SMILES only) across all configured models.

Task: predict BACE-1 inhibition (Yes/No).
Output internally mapped to "1"/"0" for downstream evaluation.

Self-contained — no external `shared/` module required.
"""

import csv
import gc
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import torch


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
    """Return a filesystem-safe short name for output filenames."""
    return model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")


def load_model(model_name):
    """Load model/tokenizer (or initialize OpenAI client). Updates module state."""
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
    """Free model/tokenizer and clear GPU cache."""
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
    """Build the full input text for a single prompt (HF models)."""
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
            # ChemLLM's bundled modeling_internlm2.py uses the old
            # past_key_values tuple API and breaks with newer transformers.
            # Disable KV caching to bypass the broken code path.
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

    # GPT-5.x models use `max_completion_tokens` instead of `max_tokens`, and
    # don't accept `temperature` overrides (they're reasoning models).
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
    """Dispatch a batch of prompts to the appropriate backend."""
    fmt = _model_cfg["format"]
    if fmt == "openai":
        return _run_inference_openai_batch(system_prompt, user_prompts, max_tokens=max_new_tokens)
    return _run_inference_batch_hf(system_prompt, user_prompts, max_new_tokens=max_new_tokens)


# =========================
# Yes/No output parser
# =========================
def parse_binary_output(model_output):
    """Map a Yes/No response to '1'/'0'. Returns None if unparseable."""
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


# =========================
# Task config
# =========================
DATASET_NAME = "BACE"
BASE_DIR = "/home/jchan51/ChemLLM/ChemLLMBench_Dataset"
TEST_PATH = f"{BASE_DIR}/BACE_test.csv"
SMILES_COL = "mol"           # BACE uses 'mol' for SMILES column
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


def build_user_prompt(smiles):
    return (
        "Please strictly follow the format, no other information can be "
        "provided. Given the SMILES string of a molecule, predict the "
        "molecular properties of a given chemical compound based on its "
        "structure, by analyzing whether it can inhibit(Yes) the Beta-site "
        "Amyloid Precursor Protein Cleaving Enzyme 1 (BACE1) or cannot "
        "inhibit(No) BACE1. Consider factors such as molecular weight, atom "
        "count, bond types, and functional groups in order to assess the "
        "compound's drug-likeness and its potential to serve as an effective "
        "therapeutic agent for Alzheimer's disease, please answer with only "
        "Yes or No.\n\n"
        f"SMILES: {smiles}"
    )


# =========================
# Run config
# =========================
MODELS_TO_RUN = [
    # "meta-llama/Llama-3.2-3B-Instruct",
    # "Qwen/Qwen3-4B-Instruct-2507",
    # "mistralai/Mistral-7B-Instruct-v0.3",
    # "AI4Chem/ChemLLM-7B-Chat",
    # # "osunlp/LlaSMol-Mistral-7B",  # handled separately with SMolInstruct-format prompts
    # "OpenDFM/ChemDFM-v1.0-13B",
    # # "Qwen/Qwen3-30B-A3B-Thinking-2507",  # skip for now (heavy + thinking-mode)
    # "gpt-4o-mini",
    "gpt-5.4-nano",
]

PROMPT_TYPES = ["zero_shot"]
BATCH_SIZE = 8
TEST_LIMIT = None


def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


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

    for model_name in MODELS_TO_RUN:
        print(f"\n{'#' * 60}\nMODEL: {model_name}\n{'#' * 60}")
        load_model(model_name)
        model_short = get_model_short(model_name)

        for prompt_type in PROMPT_TYPES:
            out_name = f"{model_short}_{DATASET_NAME}_smiles_only_{prompt_type}.jsonl"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            if os.path.exists(out_path):
                print(f"  [SKIP] {out_name} already exists")
                continue
            print(f"  Prompt: {prompt_type}")

            batch_meta = []
            for idx, example in valid_examples:
                smiles = example.get(SMILES_COL, "").strip()
                true_label = example.get(LABEL_COL, None)
                user_prompt = build_user_prompt(smiles)
                batch_meta.append((idx, smiles, true_label, user_prompt))

            final_outputs = []
            for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                user_prompts = [b[3] for b in batch]
                model_outputs = run_inference_batch(SYSTEM_PROMPT, user_prompts)
                for (idx, smiles, true_label, _), model_output in zip(batch, model_outputs):
                    predicted_label = parse_binary_output(model_output)
                    final_outputs.append({
                        "id": idx,
                        "smiles": smiles,
                        "true_label": true_label,
                        "dataset": DATASET_NAME,
                        "assay": LABEL_COL,
                        "condition": "smiles_only",
                        "prompt_type": prompt_type,
                        "model_output": model_output,
                        "predicted_label": predicted_label,
                    })
                done = min(batch_start + BATCH_SIZE, len(batch_meta))
                print(f"    {done}/{len(batch_meta)} done")

            with open(out_path, "w", encoding="utf-8") as f:
                for row in final_outputs:
                    f.write(json.dumps(row) + "\n")
            print(f"  Saved {len(final_outputs)} rows -> {out_name}")

        unload_model()


if __name__ == "__main__":
    main()
