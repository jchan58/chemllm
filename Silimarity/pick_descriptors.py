"""
pick_descriptors.py — one-time feature selection for the smiles_rdkit conditions.

For each task (BBBP, BACE, HIV, ClinTox, Tox21):
  1. Load train CSV
  2. Parse SMILES via RDKit; compute ~210 standard RDKit descriptors per molecule
  3. Drop columns with too many NaN / near-zero variance
  4. Rank features three ways:
       * Random Forest feature_importances_
       * Mutual information (mutual_info_classif)
       * L1-regularized Logistic Regression coefficient magnitudes
  5. Average rank across the three methods -> consensus ranking
  6. Deduplicate: walk down the consensus list, skip any feature with
     |Pearson r| > DEDUP_THRESHOLD against an already-picked higher-ranked feature
  7. Take top TOP_K
  8. Fit RF on top-K alone and report its test accuracy (the ML ceiling)
  9. Save {top_features, per_method_ranks, rf_test_acc} to:
        <BASE_DIR>/{TASK}/descriptors.json

Train labels only -- never the test labels -- are used to pick features.
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Silence RDKit's verbose warnings about unparseable SMILES
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


# =========================
# Config
# =========================
DATA_DIR = "/home/jchan51/ChemLLM/ChemLLMBench_Dataset"
OUTPUT_BASE = "/home/jchan51/ChemLLM/GPM/Baseline_1/property_prediction"

TOP_K = 10
DEDUP_THRESHOLD = 0.9          # drop features whose |Pearson r| > this against an earlier pick
MAX_TRAIN_ROWS = 10000         # subsample large train sets (mainly affects HIV)
NAN_THRESHOLD = 0.10           # drop descriptors with > 10% NaN
NEAR_ZERO_VAR_THRESHOLD = 1e-6 # drop descriptors with variance below this
RANDOM_SEED = 42

TOX21_ASSAYS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]

TASKS = {
    "BBBP":    {"train": "BBBP_train.csv",    "test": "BBBP_test.csv",    "smiles_col": "smiles", "label_col": "p_np"},
    "BACE":    {"train": "BACE_train.csv",    "test": "BACE_test.csv",    "smiles_col": "mol",    "label_col": "Class"},
    "HIV":     {"train": "HIV_train.csv",     "test": "HIV_test.csv",     "smiles_col": "smiles", "label_col": "HIV_active"},
    "ClinTox": {"train": "ClinTox_train.csv", "test": "ClinTox_test.csv", "smiles_col": "smiles", "label_col": "CT_TOX"},
    "Tox21":   {"train": "Tox21_train.csv",   "test": "Tox21_test.csv",   "smiles_col": "smiles", "label_col": None},
}


# =========================
# RDKit descriptor extraction
# =========================
# Descriptors.descList is a list of (name, function) pairs covering ~210 descriptors.
DESCRIPTOR_NAMES = [name for name, _ in Descriptors.descList]
DESCRIPTOR_FNS = dict(Descriptors.descList)


def smiles_to_descriptors(smiles):
    """Compute the full RDKit descriptor vector. Returns dict, or None if parse fails."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    out = {}
    for name in DESCRIPTOR_NAMES:
        try:
            out[name] = DESCRIPTOR_FNS[name](mol)
        except Exception:
            out[name] = np.nan
    return out


def build_descriptor_matrix(smiles_list, label_array, dataset_name=""):
    """
    Parse SMILES, compute descriptors, drop bad rows (parse failures).
    Returns (X_df, y_array) where X_df has descriptor columns and y is aligned.
    """
    rows = []
    keep_y = []
    n_parse_fail = 0
    n = len(smiles_list)
    for i, (smi, y) in enumerate(zip(smiles_list, label_array)):
        if not isinstance(smi, str) or not smi.strip():
            n_parse_fail += 1
            continue
        desc = smiles_to_descriptors(smi.strip())
        if desc is None:
            n_parse_fail += 1
            continue
        rows.append(desc)
        keep_y.append(y)
        if (i + 1) % 1000 == 0:
            print(f"    [{dataset_name}] descriptors: {i + 1}/{n}")
    X_df = pd.DataFrame(rows)
    y_arr = np.array(keep_y)
    if n_parse_fail:
        print(f"    [{dataset_name}] skipped {n_parse_fail} unparseable SMILES")
    return X_df, y_arr


def clean_descriptor_matrix(X_df):
    """Drop columns with too many NaN or near-zero variance. Fill remaining NaN with column mean.
    Also clip extreme values that exceed float32 range (Ipc and similar descriptors can return
    very large finite numbers that sklearn rejects when it casts to float32)."""
    # Drop high-NaN columns
    nan_frac = X_df.isna().mean()
    keep_cols = nan_frac[nan_frac <= NAN_THRESHOLD].index.tolist()
    X_df = X_df[keep_cols].copy()

    # Replace inf with NaN
    X_df = X_df.replace([np.inf, -np.inf], np.nan)

    # Clip extreme finite values to a safe range (well within float32 limits).
    # Some RDKit descriptors (notably Ipc) return values >1e30 for complex molecules.
    FLOAT32_SAFE_MAX = 1e30
    X_df = X_df.clip(lower=-FLOAT32_SAFE_MAX, upper=FLOAT32_SAFE_MAX)

    # Fill remaining NaN with column mean
    X_df = X_df.fillna(X_df.mean(numeric_only=True))
    # If a whole column is NaN (mean is NaN), drop it
    X_df = X_df.dropna(axis=1, how="any")

    # Drop near-zero variance
    variances = X_df.var()
    keep_cols = variances[variances > NEAR_ZERO_VAR_THRESHOLD].index.tolist()
    X_df = X_df[keep_cols].copy()
    return X_df


# =========================
# Feature ranking
# =========================
def rank_by_rf(X, y, seed=RANDOM_SEED):
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None, n_jobs=-1, random_state=seed
    )
    rf.fit(X, y)
    return pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)


def rank_by_mi(X, y, seed=RANDOM_SEED):
    scores = mutual_info_classif(X, y, random_state=seed)
    return pd.Series(scores, index=X.columns).sort_values(ascending=False)


def rank_by_l1(X, y, seed=RANDOM_SEED):
    """L1 logistic regression coefficients. Requires scaling for fair comparison across features."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(
        penalty="l1", solver="liblinear", C=0.1, max_iter=2000, random_state=seed,
    )
    clf.fit(Xs, y)
    coefs = np.abs(clf.coef_[0])
    return pd.Series(coefs, index=X.columns).sort_values(ascending=False)


def consensus_rank(*rankings):
    """
    Take several pd.Series (score by feature), convert each to rank, average ranks.
    Lower mean rank = better. Returns pd.Series sorted ascending by mean rank.
    """
    rank_frames = []
    for r in rankings:
        # Rank descending by score: best feature gets rank 1
        rank_frames.append(r.rank(ascending=False, method="min"))
    rank_df = pd.concat(rank_frames, axis=1)
    # Any feature missing from a method gets the worst rank
    rank_df = rank_df.fillna(rank_df.max().max() + 1)
    mean_rank = rank_df.mean(axis=1)
    return mean_rank.sort_values()


def dedup_top_k(X_df, sorted_features, k, corr_threshold):
    """
    Walk down sorted_features and keep one feature at a time. Skip any feature
    whose |Pearson r| > corr_threshold against any already-picked higher-ranked feature.
    """
    picked = []
    for f in sorted_features:
        if f not in X_df.columns:
            continue
        keep = True
        for p in picked:
            r = X_df[f].corr(X_df[p])
            if pd.notna(r) and abs(r) > corr_threshold:
                keep = False
                break
        if keep:
            picked.append(f)
            if len(picked) == k:
                break
    return picked


# =========================
# Per-task pipeline
# =========================
def load_task_data(task_name, cfg, split):
    """Load train or test CSV for a task. Returns (smiles_list, y_array)."""
    fname = cfg["train"] if split == "train" else cfg["test"]
    df = pd.read_csv(os.path.join(DATA_DIR, fname))
    smiles_col = cfg["smiles_col"]

    if task_name == "Tox21":
        # Collapse 12 assays to "active in any assay" for selection purposes only.
        # Rows where all 12 assays are missing are dropped.
        assay_df = df[TOX21_ASSAYS].apply(pd.to_numeric, errors="coerce")
        any_active = (assay_df == 1).any(axis=1)
        any_label = assay_df.notna().any(axis=1)
        keep = any_label & df[smiles_col].notna()
        smiles = df.loc[keep, smiles_col].astype(str).tolist()
        y = any_active[keep].astype(int).to_numpy()
    else:
        label_col = cfg["label_col"]
        keep = df[smiles_col].notna() & df[label_col].notna()
        df = df[keep]
        # Some labels are strings ("1"/"0") -- coerce to int
        y = pd.to_numeric(df[label_col], errors="coerce")
        keep2 = y.notna()
        df = df[keep2.values]
        y = y[keep2].astype(int).to_numpy()
        smiles = df[smiles_col].astype(str).tolist()

    return smiles, y


def process_task(task_name, cfg):
    print(f"\n{'=' * 60}\n{task_name}\n{'=' * 60}")

    # ---- Load train ----
    print(f"Loading {cfg['train']}...")
    train_smiles, train_y = load_task_data(task_name, cfg, "train")
    print(f"  train: {len(train_smiles)} molecules, "
          f"positive rate = {train_y.mean():.3f}")

    # Subsample large training sets
    if len(train_smiles) > MAX_TRAIN_ROWS:
        rng = np.random.default_rng(RANDOM_SEED)
        idx = rng.choice(len(train_smiles), size=MAX_TRAIN_ROWS, replace=False)
        train_smiles = [train_smiles[i] for i in idx]
        train_y = train_y[idx]
        print(f"  subsampled to {MAX_TRAIN_ROWS} for feature selection "
              f"(positive rate {train_y.mean():.3f})")

    # ---- Compute descriptors on train ----
    print(f"Computing RDKit descriptors for {len(train_smiles)} train molecules...")
    X_train, y_train = build_descriptor_matrix(train_smiles, train_y, task_name + "-train")
    print(f"  Got {X_train.shape[0]} valid rows, {X_train.shape[1]} raw descriptors")
    X_train = clean_descriptor_matrix(X_train)
    print(f"  After cleaning: {X_train.shape[1]} descriptors retained")

    # ---- Three rankings ----
    print("Ranking features (RF / MI / L1 logreg)...")
    r_rf = rank_by_rf(X_train, y_train)
    r_mi = rank_by_mi(X_train, y_train)
    r_l1 = rank_by_l1(X_train, y_train)
    consensus = consensus_rank(r_rf, r_mi, r_l1)

    # ---- Dedup + top-K ----
    top_features = dedup_top_k(
        X_train, consensus.index.tolist(), k=TOP_K, corr_threshold=DEDUP_THRESHOLD
    )
    print(f"  Top-{TOP_K} after correlation dedup (|r| > {DEDUP_THRESHOLD}):")
    for i, f in enumerate(top_features, 1):
        rf_rank = int(r_rf.rank(ascending=False, method="min")[f])
        mi_rank = int(r_mi.rank(ascending=False, method="min")[f])
        l1_rank = int(r_l1.rank(ascending=False, method="min")[f])
        print(f"    {i:2d}. {f:40s}  (RF rank {rf_rank}, MI rank {mi_rank}, L1 rank {l1_rank})")

    # ---- Per-method top-10 for inspection ----
    per_method = {
        "random_forest_top10": r_rf.head(10).index.tolist(),
        "mutual_info_top10":   r_mi.head(10).index.tolist(),
        "l1_logreg_top10":     r_l1.head(10).index.tolist(),
    }

    # ---- Sanity check: RF on top-K, train + test accuracy ----
    print(f"Loading {cfg['test']} for sanity-check accuracy...")
    test_smiles, test_y = load_task_data(task_name, cfg, "test")
    X_test, y_test = build_descriptor_matrix(test_smiles, test_y, task_name + "-test")
    # Align test columns to top_features (and the cleaned set)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)
    # Use train means to fill test NaN
    for col in top_features:
        if col not in X_test.columns:
            X_test[col] = X_train[col].mean()
        X_test[col] = X_test[col].fillna(X_train[col].mean())
    # Apply same clipping the train side got
    FLOAT32_SAFE_MAX = 1e30
    X_test[top_features] = X_test[top_features].clip(
        lower=-FLOAT32_SAFE_MAX, upper=FLOAT32_SAFE_MAX
    )

    rf_ceiling = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_SEED)
    rf_ceiling.fit(X_train[top_features], y_train)
    train_acc = accuracy_score(y_train, rf_ceiling.predict(X_train[top_features]))
    test_acc = accuracy_score(y_test, rf_ceiling.predict(X_test[top_features]))
    print(f"  RF ceiling on top-{TOP_K}: train acc = {train_acc:.3f}, test acc = {test_acc:.3f}")

    # ---- Save ----
    out_dir = os.path.join(OUTPUT_BASE, task_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "descriptors.json")
    payload = {
        "task": task_name,
        "top_features": top_features,
        "per_method_top10": per_method,
        "rf_ceiling_train_acc": float(train_acc),
        "rf_ceiling_test_acc": float(test_acc),
        "n_train_used": int(len(y_train)),
        "n_test_used": int(len(y_test)),
        "dedup_threshold": DEDUP_THRESHOLD,
        "max_train_rows": MAX_TRAIN_ROWS,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  Saved -> {out_path}")
    return payload


def main():
    print(f"RDKit descriptors available: {len(DESCRIPTOR_NAMES)}")
    summaries = {}
    for task_name, cfg in TASKS.items():
        summaries[task_name] = process_task(task_name, cfg)

    print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
    for task, payload in summaries.items():
        print(f"\n{task}: RF ceiling test acc = {payload['rf_ceiling_test_acc']:.3f}")
        print(f"  top-{TOP_K}: {payload['top_features']}")


if __name__ == "__main__":
    main()
