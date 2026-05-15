"""
inspect_pickle.py — Dump the structure of the USPTO-50K pickle so we can see
what fields exist (class labels?) and what format the SMILES are stored in
(atom-mapped?).
"""

import pickle
from pprint import pprint

PICKLE_PATH = "/home/jchan51/ChemLLM/GPM/Benchmarks/ChemLLMBench/data/retro/uspto_50.pickle"

with open(PICKLE_PATH, "rb") as f:
    data = pickle.load(f)

print("=" * 60)
print(f"Top-level type: {type(data).__name__}")

# Figure out shape
if isinstance(data, dict):
    print(f"Dict keys: {list(data.keys())[:20]}")
    # Try common splits
    for split_key in ("train", "test", "val", "valid"):
        if split_key in data:
            sub = data[split_key]
            print(f"\ndata['{split_key}'] -> {type(sub).__name__}, len={len(sub) if hasattr(sub, '__len__') else '?'}")
            sample = sub.iloc[0] if hasattr(sub, "iloc") else (sub[0] if hasattr(sub, "__getitem__") else None)
            if sample is not None:
                print(f"First row: {sample}")
                if hasattr(sample, "keys"):
                    print(f"Row keys: {list(sample.keys())}")
    # Pandas-style?
    try:
        import pandas as pd
        if isinstance(data, pd.DataFrame):
            print(f"DataFrame columns: {list(data.columns)}")
            print(f"First row:\n{data.iloc[0]}")
    except ImportError:
        pass

elif isinstance(data, list):
    print(f"List length: {len(data)}")
    print(f"\nFirst element type: {type(data[0]).__name__}")
    print(f"First element:")
    pprint(data[0])
    if isinstance(data[0], dict):
        print(f"\nFirst element keys: {list(data[0].keys())}")
        # Check a few entries to see if fields are consistent
        all_keys = set()
        for e in data[:100]:
            if isinstance(e, dict):
                all_keys.update(e.keys())
        print(f"All keys seen in first 100 entries: {sorted(all_keys)}")

else:
    # pandas DataFrame possibly
    try:
        import pandas as pd
        if isinstance(data, pd.DataFrame):
            print(f"DataFrame shape: {data.shape}")
            print(f"Columns: {list(data.columns)}")
            print(f"\nFirst row:")
            print(data.iloc[0])
            print(f"\nSecond row:")
            print(data.iloc[1])
    except ImportError:
        print("Couldn't import pandas. Dumping raw:")
        print(data)

# Atom map detection: scan a few SMILES strings for ":N]" pattern
print("\n" + "=" * 60)
print("ATOM MAP CHECK")
print("=" * 60)

def find_smiles_strings(obj, depth=0, max_strings=10, found=None):
    if found is None:
        found = []
    if len(found) >= max_strings or depth > 5:
        return found
    if isinstance(obj, str) and len(obj) > 5 and (">" in obj or "." in obj or "C" in obj or "c" in obj):
        # Heuristic: looks like a SMILES
        found.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            find_smiles_strings(v, depth + 1, max_strings, found)
    elif isinstance(obj, (list, tuple)):
        for v in obj[:5]:
            find_smiles_strings(v, depth + 1, max_strings, found)
    return found

# Grab sample SMILES from a few entries
samples = []
try:
    if isinstance(data, list):
        for entry in data[:5]:
            samples.extend(find_smiles_strings(entry))
    elif hasattr(data, "iloc"):  # DataFrame
        for i in range(min(5, len(data))):
            samples.extend(find_smiles_strings(data.iloc[i].to_dict()))
    elif isinstance(data, dict):
        for k, v in list(data.items())[:5]:
            samples.extend(find_smiles_strings(v))
except Exception as e:
    print(f"Sample extraction failed: {e}")

samples = samples[:10]
n_mapped = sum(1 for s in samples if ":" in s and "]" in s)
print(f"Sampled SMILES-like strings: {len(samples)}")
for s in samples[:5]:
    has_map = ":" in s and "]" in s
    short = s if len(s) < 120 else s[:117] + "..."
    print(f"  [{'MAPPED' if has_map else 'unmapped'}] {short}")
print(f"\n{n_mapped}/{len(samples)} appear to have atom maps")