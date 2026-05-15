"""
run_ablation.py

BBBP ablation script with multiple similarity strategies for retrieval.

Retrieval strategies compared:
  - morgan                   : Tanimoto on ECFP4 (baseline)
  - rdkit_desc_unweighted    : Cosine similarity on standardized RDKit descriptors
  - rdkit_desc_weighted      : Cosine similarity on standardized + importance-weighted descriptors
  - hybrid_morgan_desc       : Convex combination of Morgan and weighted descriptor similarity

Set RETRIEVAL_COMPARISON_ONLY = True to run only the four similarity-comparison conditions.
"""

import os
import csv
import html
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pubchempy as pcp
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


# =========================
# Run configuration
# =========================
MODELS_TO_RUN = [
    "Qwen/Qwen3-4B",
]

BASE_DIR = "/home/jchan51/ChemLLM/ChemLLMBench_Dataset/"
OUTPUT_DIR = "/home/jchan51/ChemLLM/ChemLLMBench/ablation_results_agents_bb"
CACHE_PATH = "/home/jchan51/ChemLLM/ChemLLMBench_Dataset/synonyms_cache.json"
B3DB_PATH = "/home/jchan51/ChemLLM/B3DB/b3db.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

TEST_LIMIT = None

# Mode flags
AGENTIC_ONLY = False
RETRIEVAL_COMPARISON_ONLY = True  # If True, run only morgan + rdkit_desc + hybrid conditions

PROMPT_TYPES = ["zero_shot"]
BATCH_SIZE = 8
TOP_K = 3
HYBRID_ALPHA = 0.5
MAX_SIM = 0.9

# Similarity threshold below which retrieval is flagged as weak evidence
RETRIEVAL_WEAK_SIM_THRESHOLD = 0.4

# PubMed web search settings
PUBMED_MAX_QUERIES = 6
PUBMED_MAX_RESULTS_PER_QUERY = 2
PUBMED_SLEEP_SECONDS = 0.8
PUBMED_RECOMMENDER_TOP_K = 5
PUBMED_MAX_CANDIDATE_ARTICLES = 30
PUBMED_MAX_CANDIDATE_NAMES = 4

ERROR_IDS = None

DATASET_CONFIGS = {
    "BBBP": {
        "train_path": f"{BASE_DIR}/BBBP_train.csv",
        "test_path": f"{BASE_DIR}/BBBP_test.csv",
        "smiles_col": "smiles",
        "label_col": "p_np",
        "task_desc": "whether the molecule crosses the blood-brain barrier (1=permeable, 0=not permeable)",
    },
}

CONDITIONS = [
    {"name": "smiles_only", "use_synonyms": False, "use_rdkit": False, "retrieval": None, "enrich_retrieved": False, "agentic": False},
    {"name": "smiles_synonyms", "use_synonyms": True, "use_rdkit": False, "retrieval": None, "enrich_retrieved": False, "agentic": False},
    {"name": "smiles_rdkit", "use_synonyms": False, "use_rdkit": True, "retrieval": None, "enrich_retrieved": False, "agentic": False},
    {"name": "smiles_synonyms_rdkit", "use_synonyms": True, "use_rdkit": True, "retrieval": None, "enrich_retrieved": False, "agentic": False},

    # --- Retrieval comparison conditions ---
    {"name": "smiles_retrieval_morgan", "use_synonyms": False, "use_rdkit": False, "retrieval": "morgan", "enrich_retrieved": False, "agentic": False},
    {"name": "smiles_retrieval_rdkit_desc_weighted", "use_synonyms": False, "use_rdkit": False, "retrieval": "rdkit_desc_weighted", "enrich_retrieved": False, "agentic": False},
    {"name": "smiles_retrieval_hybrid_morgan_desc", "use_synonyms": False, "use_rdkit": False, "retrieval": "hybrid_morgan_desc", "enrich_retrieved": False, "agentic": False},

    # --- Existing combined / enrichment conditions ---
    {"name": "smiles_synonyms_rdkit_retrieval_morgan", "use_synonyms": True, "use_rdkit": True, "retrieval": "morgan", "enrich_retrieved": False, "agentic": False},
    {"name": "smiles_retrieval_morgan_enriched_rdkit", "use_synonyms": False, "use_rdkit": False, "retrieval": "morgan", "enrich_retrieved": True, "enrich_rdkit": True, "enrich_synonyms": False, "agentic": False},
    {"name": "smiles_retrieval_morgan_enriched_synonyms", "use_synonyms": False, "use_rdkit": False, "retrieval": "morgan", "enrich_retrieved": True, "enrich_rdkit": False, "enrich_synonyms": True, "agentic": False},
    {"name": "smiles_retrieval_morgan_enriched_both", "use_synonyms": False, "use_rdkit": False, "retrieval": "morgan", "enrich_retrieved": True, "enrich_rdkit": True, "enrich_synonyms": True, "agentic": False},

    # --- Agentic condition ---
    {"name": "agentic_plan_then_predict", "use_synonyms": True, "use_rdkit": True, "retrieval": "morgan", "enrich_retrieved": False, "agentic": True},
]

if RETRIEVAL_COMPARISON_ONLY:
    comparison_names = {
        "smiles_retrieval_morgan",
        "smiles_retrieval_rdkit_desc_weighted",
        "smiles_retrieval_hybrid_morgan_desc",
    }
    CONDITIONS = [c for c in CONDITIONS if c["name"] in comparison_names]
    print(f"Running retrieval comparison only: {[c['name'] for c in CONDITIONS]}")
elif AGENTIC_ONLY:
    CONDITIONS = [c for c in CONDITIONS if c.get("agentic", False)]
    print(f"Running agentic condition only: {[c['name'] for c in CONDITIONS]}")

MODEL_REGISTRY = {
    "Qwen/Qwen3-4B": {"format": "qwen", "dtype": "auto", "use_fast": True},
    "Qwen/Qwen3-4B-Instruct-2507": {"format": "qwen", "dtype": "auto", "use_fast": True},
    "mistralai/Mistral-7B-Instruct-v0.3": {"format": "chat", "dtype": "auto", "use_fast": True},
    "mistralai/Ministral-3-3B-Instruct-2512": {"format": "chat", "dtype": "auto", "use_fast": True},
    "meta-llama/Llama-3.2-3B-Instruct": {"format": "chat", "dtype": "auto", "use_fast": True},
    "meta-llama/Llama-3.2-1B-Instruct": {"format": "chat", "dtype": "auto", "use_fast": True},
    "futurehouse/ether0": {"format": "chat", "dtype": "bfloat16", "use_fast": True},
    "OpenDFM/ChemDFM-v1.0-13B": {"format": "chemdfm", "dtype": "auto", "use_fast": False},
    "facebook/galactica-30b": {"format": "galactica", "dtype": "float16", "use_fast": True},
    "google/medgemma-27b-it": {"format": "chat", "dtype": "bfloat16", "use_fast": True},
    "gpt-4o-mini": {"format": "openai"},
}

model = None
tokenizer = None
model_cfg = None
model_short = None
openai_client = None


# =========================
# Model loading
# =========================
def load_model(model_name):
    global model, tokenizer, model_cfg, model_short, openai_client

    cfg = MODEL_REGISTRY.get(model_name)
    if cfg is None:
        raise ValueError(f"Unknown model: {model_name}")

    model_cfg = cfg
    model_short = model_name.split("/")[-1].lower().replace("-", "_").replace(".", "_")

    if cfg["format"] == "openai":
        from openai import OpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable not set.")
        openai_client = OpenAI(api_key=api_key)
        model = None
        tokenizer = None
        print(f"Using OpenAI API: {model_name}")
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=cfg["use_fast"])
    if cfg["format"] == "galactica":
        tokenizer.padding_side = "left"

    dtype_map = {"auto": "auto", "bfloat16": torch.bfloat16, "float16": torch.float16}
    torch_dtype = dtype_map[cfg["dtype"]]
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype, device_map="auto")
    print(f"Model loaded: {model_name}")


def unload_model():
    global model, tokenizer, openai_client
    import gc
    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer
    model = None
    tokenizer = None
    openai_client = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Model unloaded.")


# =========================
# Data loading
# =========================
def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_b3db(path, train_path, test_path):
    df = pd.read_csv(path)
    df = df[["smiles", "label"]].copy()
    df = df.dropna(subset=["smiles", "label"])
    df["label"] = df["label"].astype(int).astype(str)
    df = df.rename(columns={"label": "p_np"})
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    exclude = set(train_df["smiles"].dropna().tolist()) | set(test_df["smiles"].dropna().tolist())
    df = df[~df["smiles"].isin(exclude)]
    print(f"B3DB after removing overlap: {len(df)} molecules")
    return df.to_dict("records")


b3db_data = load_b3db(B3DB_PATH, f"{BASE_DIR}/BBBP_train.csv", f"{BASE_DIR}/BBBP_test.csv")


# =========================
# Synonyms cache / PubChem
# =========================
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, "r") as f:
        synonyms_cache = json.load(f)
    print(f"Synonyms cache loaded: {len(synonyms_cache)} entries")
else:
    synonyms_cache = {}

_cache_dirty = False


def _save_cache():
    global _cache_dirty
    if _cache_dirty:
        with open(CACHE_PATH, "w") as f:
            json.dump(synonyms_cache, f)
        _cache_dirty = False


def fetch_pubchem(canonical_smiles, max_synonyms=20, retries=3):
    for attempt in range(retries):
        try:
            compounds = pcp.get_compounds(canonical_smiles, namespace="smiles")
            if not compounds:
                return {"cid": None, "iupac_name": None, "synonyms": []}
            compound = compounds[0]
            cid = compound.cid
            iupac_name = getattr(compound, "iupac_name", None)
            synonyms = []
            try:
                syn_data = pcp.get_synonyms(cid, namespace="cid")
                if syn_data and isinstance(syn_data, list):
                    synonyms = syn_data[0].get("Synonym", [])[:max_synonyms]
            except Exception:
                pass
            return {"cid": cid, "iupac_name": iupac_name, "synonyms": synonyms}
        except Exception:
            if attempt < retries - 1:
                time.sleep(2)
    return {"cid": None, "iupac_name": None, "synonyms": [], "error": "fetch failed"}


# =========================
# Name helpers
# =========================
BAD_NAME_PREFIXES = (
    "refchem:", "chembl", "schembl", "dtxsid", "dtxcid", "unii-", "chebi:",
    "hmdb", "hms", "akos", "ccg-", "ncgc", "spectrum_", "mls", "smr",
    "sr-", "brn ", "cas-",
)


def is_bad_name(name):
    if not name:
        return True
    cleaned = name.strip()
    lower = cleaned.lower()
    if len(cleaned) < 3 or len(cleaned) > 80:
        return True
    if re.match(r"^[\d\-]+$", cleaned):
        return True
    if re.match(r"^[A-Z0-9\-]{8,}$", cleaned) and not any(c.islower() for c in cleaned):
        return True
    if any(lower.startswith(prefix) for prefix in BAD_NAME_PREFIXES):
        return True
    if lower in {"unavailable", "none", "null"}:
        return True
    if re.match(r"^c\d+h\d+", lower):
        return True
    return False


def extract_candidate_names(syn_text, max_names=8):
    if not syn_text or "unavailable" in syn_text.lower():
        return []
    names = []
    iupac = None
    in_synonyms = False
    for raw_line in syn_text.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("IUPAC name:"):
            iupac = line.replace("IUPAC name:", "").strip()
            continue
        if line.startswith("Synonyms:"):
            in_synonyms = True
            continue
        if in_synonyms and not is_bad_name(line):
            names.append(line)
    deduped = []
    seen = set()
    for name in names:
        key = name.lower()
        if key not in seen:
            deduped.append(name)
            seen.add(key)
    if len(deduped) < 2 and iupac and not is_bad_name(iupac) and len(iupac) < 45:
        key = iupac.lower()
        if key not in seen:
            deduped.append(iupac)
    return deduped[:max_names]


def extract_drug_name(syn_text):
    names = extract_candidate_names(syn_text, max_names=1)
    return names[0] if names else None


# =========================
# PubMed web search (primary web_search backend)
# =========================
CNS_TERMS = [
    "blood-brain barrier", "blood brain barrier", "bbb", "brain",
    "cerebrospinal fluid", "csf", "central nervous system", "cns",
    "spinal cord", "intrathecal", "extrathecal",
]
EXPOSURE_TERMS = [
    "concentration", "concentrations", "penetration", "permeability",
    "distribution", "pharmacokinetic", "pharmacokinetics", "uptake",
    "transport", "brain-to-plasma", "plasma", "microdialysis",
    "detected", "levels", "bioavailability", "diffusion",
]
DIRECT_EXPOSURE_TERMS = [
    "concentration", "concentrations", "penetration", "permeability",
    "distribution", "pharmacokinetic", "pharmacokinetics", "uptake",
    "transport", "brain-to-plasma", "microdialysis", "detected",
    "levels", "bioavailability", "diffusion",
]
NOISE_TERMS = [
    "case report", "case reports", "prophylaxis", "susceptibility", "resistance",
    "resistant", "empirical treatment", "treatment outcome", "infection", "sepsis",
    "meningitis", "pneumonia", "surgical site infection", "antimicrobial prophylaxis",
    "microbial sensitivity", "antibiotic resistance", "isolated from", "blood culture",
]
POSITIVE_MESH_WEIGHTS = {
    "Blood-Brain Barrier": 10, "Cerebrospinal Fluid": 8, "Brain": 6,
    "Central Nervous System": 5, "Drug Distribution": 9, "Pharmacokinetics": 9,
    "Tissue Distribution": 7, "Biological Transport": 6, "Microdialysis": 8,
    "Administration, Intravenous": 3, "Brain Chemistry": 5,
    "Central Nervous System Agents": 4, "drug effects": 4, "pharmacokinetics": 8, "metabolism": 2,
}
NEGATIVE_MESH_WEIGHTS = {
    "Case Reports": -8, "Treatment Outcome": -4, "Drug Resistance, Microbial": -8,
    "Microbial Sensitivity Tests": -7, "Meningitis": -4, "Sepsis": -4,
    "Pneumonia": -4, "Neurosurgical Procedures": -4, "Surgical Wound Infection": -4,
    "Anti-Bacterial Agents": -2, "therapeutic use": -3, "microbiology": -3,
}


def strip_xml_tags(value):
    return html.unescape(re.sub(r"<[^>]+>", "", value or "")).strip()


def extract_mesh_terms(block):
    terms = []
    for match in re.findall(r"<DescriptorName[^>]*>(.*?)</DescriptorName>", block, re.DOTALL):
        clean = strip_xml_tags(match)
        if clean:
            terms.append(clean)
    for match in re.findall(r"<QualifierName[^>]*>(.*?)</QualifierName>", block, re.DOTALL):
        clean = strip_xml_tags(match)
        if clean:
            terms.append(clean)
    seen = set()
    out = []
    for term in terms:
        key = term.lower()
        if key not in seen:
            out.append(term)
            seen.add(key)
    return out


def extract_publication_types(block):
    types = []
    for match in re.findall(r"<PublicationType[^>]*>(.*?)</PublicationType>", block, re.DOTALL):
        clean = strip_xml_tags(match)
        if clean:
            types.append(clean)
    seen = set()
    out = []
    for item in types:
        key = item.lower()
        if key not in seen:
            out.append(item)
            seen.add(key)
    return out


def contains_any(text_value, terms):
    lower = (text_value or "").lower()
    return any(term.lower() in lower for term in terms)


def contains_compound_name(text_value, candidate_names):
    lower = (text_value or "").lower()
    for name in candidate_names:
        if not name or is_bad_name(name):
            continue
        name_lower = name.lower().strip()
        if len(name_lower) < 4:
            continue
        if name_lower in lower:
            return True
    return False


def split_sentences(text_value):
    text_value = re.sub(r"\s+", " ", text_value or "").strip()
    if not text_value:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text_value) if s.strip()]


def direct_evidence_sentences(article, candidate_names, max_sentences=3):
    text_value = f"{article.get('title', '')}. {article.get('abstract', '')}"
    sentences = split_sentences(text_value)
    hits = []
    for sent in sentences:
        if (contains_compound_name(sent, candidate_names)
                and contains_any(sent, CNS_TERMS)
                and contains_any(sent, DIRECT_EXPOSURE_TERMS)):
            hits.append(sent)
    if not hits:
        for i in range(len(sentences) - 1):
            window = f"{sentences[i]} {sentences[i + 1]}"
            if (contains_compound_name(window, candidate_names)
                    and contains_any(window, CNS_TERMS)
                    and contains_any(window, DIRECT_EXPOSURE_TERMS)):
                hits.append(window)
    return hits[:max_sentences]


def build_broad_pubmed_queries(candidate_names, max_queries=PUBMED_MAX_QUERIES):
    queries = []
    useful_names = [name for name in candidate_names if not is_bad_name(name)]
    for name in useful_names[:3]:
        quoted = f'"{name}"'
        queries.extend([
            f'{quoted} AND (("cerebrospinal fluid" OR CSF OR brain OR "blood-brain barrier" OR "blood brain barrier" OR BBB OR CNS OR "spinal cord") AND (concentration OR concentrations OR penetration OR permeability OR distribution OR pharmacokinetics OR microdialysis))',
            f'{quoted} AND ("cerebrospinal fluid" OR CSF) AND (concentration OR concentrations OR levels OR penetration)',
            f'{quoted} AND (brain OR "blood-brain barrier" OR "blood brain barrier" OR BBB) AND (distribution OR uptake OR penetration OR permeability)',
            f'{quoted} AND (intrathecal OR extrathecal OR microdialysis OR "brain concentration" OR "CSF concentration")',
        ])
    return queries[:max_queries]


def get_pubmed_articles_for_query(query, max_results=PUBMED_MAX_RESULTS_PER_QUERY):
    encoded_query = urllib.parse.quote(query)
    esearch_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=pubmed&term={encoded_query}&retmax={max_results}&retmode=json"
    )
    try:
        with urllib.request.urlopen(esearch_url, timeout=10) as resp:
            search_data = json.loads(resp.read().decode())
        pmids = search_data.get("esearchresult", {}).get("idlist", [])
    except Exception as e:
        return {"query": query, "pmids": [], "articles": [], "error": f"PubMed search failed: {e}"}
    if not pmids:
        return {"query": query, "pmids": [], "articles": [], "error": "No PubMed results found."}
    ids_str = ",".join(pmids)
    efetch_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=pubmed&id={ids_str}&rettype=abstract&retmode=xml"
    )
    try:
        with urllib.request.urlopen(efetch_url, timeout=15) as resp:
            xml_text = resp.read().decode()
    except Exception as e:
        return {"query": query, "pmids": pmids, "articles": [], "error": f"PubMed fetch failed: {e}"}
    articles = []
    article_blocks = re.findall(r"<PubmedArticle>(.*?)</PubmedArticle>", xml_text, re.DOTALL)
    for block in article_blocks[:max_results]:
        pmid_match = re.search(r"<PMID[^>]*>(.*?)</PMID>", block, re.DOTALL)
        title_match = re.search(r"<ArticleTitle>(.*?)</ArticleTitle>", block, re.DOTALL)
        abstract_matches = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", block, re.DOTALL)
        year_match = re.search(r"<PubDate>.*?<Year>(\d{4})</Year>", block, re.DOTALL)
        pmid = strip_xml_tags(pmid_match.group(1)) if pmid_match else "Unknown PMID"
        title = strip_xml_tags(title_match.group(1)) if title_match else "No title"
        abstract = " ".join(strip_xml_tags(part) for part in abstract_matches) if abstract_matches else "No abstract"
        year = year_match.group(1) if year_match else "Unknown year"
        articles.append({
            "pmid": pmid, "title": title, "abstract": abstract, "year": year,
            "query": query,
            "mesh_terms": extract_mesh_terms(block),
            "publication_types": extract_publication_types(block),
        })
    return {"query": query, "pmids": pmids, "articles": articles, "error": ""}


def mesh_weight(term):
    for key, value in POSITIVE_MESH_WEIGHTS.items():
        if term.lower() == key.lower():
            return value
    for key, value in NEGATIVE_MESH_WEIGHTS.items():
        if term.lower() == key.lower():
            return value
    return 0


def score_pubmed_article(article, candidate_names):
    updated = article.copy()
    text_value = f"{article.get('title', '')}\n{article.get('abstract', '')}"
    mesh_terms = article.get("mesh_terms", []) or []
    publication_types = article.get("publication_types", []) or []
    score = 0
    reasons = []
    for term in mesh_terms + publication_types:
        w = mesh_weight(term)
        if w:
            score += w
            reasons.append(("+" if w > 0 else "") + f"{w}:metadata:{term}")
    has_compound = contains_compound_name(text_value, candidate_names)
    has_cns = contains_any(text_value, CNS_TERMS)
    has_exposure = contains_any(text_value, EXPOSURE_TERMS)
    has_noise = contains_any(text_value, NOISE_TERMS)
    if has_compound:
        score += 3; reasons.append("+3:compound")
    else:
        score -= 6; reasons.append("-6:no_compound")
    if has_cns:
        score += 2; reasons.append("+2:CNS/BBB")
    if has_exposure:
        score += 2; reasons.append("+2:exposure")
    if has_noise:
        score -= 6; reasons.append("-6:noise")
    evidence_sents = direct_evidence_sentences(article, candidate_names)
    if evidence_sents:
        score += 14; reasons.append("+14:direct_evidence_sentence")
    else:
        score -= 8; reasons.append("-8:no_direct_evidence_sentence")
    title = article.get("title", "")
    if contains_any(title, CNS_TERMS) and contains_any(title, DIRECT_EXPOSURE_TERMS):
        score += 6; reasons.append("+6:title_CNS_exposure")
    updated.update({
        "has_compound_name": has_compound, "has_cns_term": has_cns,
        "has_exposure_term": has_exposure, "has_noise_term": has_noise,
        "direct_evidence_sentences": evidence_sents,
        "recommender_score": score, "recommender_reasons": reasons,
    })
    return updated


def recommend_pubmed_articles(articles, candidate_names, top_k=PUBMED_RECOMMENDER_TOP_K):
    if not articles:
        return []
    scored = [score_pubmed_article(article, candidate_names) for article in articles]
    scored.sort(key=lambda a: a.get("recommender_score", 0), reverse=True)
    direct = [a for a in scored if a.get("direct_evidence_sentences")]
    if direct:
        direct_pmids = {a.get("pmid") for a in direct}
        fallback = [a for a in scored if a.get("pmid") not in direct_pmids]
        return (direct + fallback)[:top_k]
    return scored[:top_k]


def get_web_search_text(syn_text, smiles):
    candidate_names = extract_candidate_names(syn_text, max_names=PUBMED_MAX_CANDIDATE_NAMES)
    if not candidate_names:
        return {"text": "No searchable drug name found — web search skipped.", "recommended_articles": [], "query_logs": [], "num_unique_pmids": 0}

    broad_queries = build_broad_pubmed_queries(candidate_names, max_queries=PUBMED_MAX_QUERIES)
    articles_by_pmid = {}
    query_logs = []

    for query in broad_queries[:PUBMED_MAX_QUERIES]:
        result = get_pubmed_articles_for_query(query, max_results=PUBMED_MAX_RESULTS_PER_QUERY)
        query_logs.append({"query": query, "pmids": result.get("pmids", []), "error": result.get("error", "")})
        for article in result.get("articles", []):
            pmid = article.get("pmid")
            if pmid and pmid not in articles_by_pmid:
                articles_by_pmid[pmid] = article
        if len(articles_by_pmid) >= PUBMED_MAX_CANDIDATE_ARTICLES:
            break
        time.sleep(PUBMED_SLEEP_SECONDS)

    recommended = recommend_pubmed_articles(list(articles_by_pmid.values()), candidate_names)

    if not recommended:
        text = (
            f"PubMed web search found no direct BBB/CNS evidence.\n"
            f"Candidate names: {json.dumps(candidate_names)}\n"
            "Queries tried:\n" + "\n".join(f"- {log['query']} -> PMIDs={log.get('pmids', [])}" for log in query_logs)
        )
    else:
        parts = [
            "PubMed BBB/CNS evidence (MeSH-guided recommender)",
            f"Candidate names: {json.dumps(candidate_names)}",
            "Top recommended articles (ranked by direct BBB/CNS exposure evidence):",
        ]
        for i, article in enumerate(recommended, 1):
            abstract = article.get("abstract", "No abstract")
            if len(abstract) > 900:
                abstract = abstract[:900] + "..."
            parts.append(
                f"Rank {i}\nPMID: {article.get('pmid')}\n"
                f"Title: {article.get('title')} ({article.get('year')})\n"
                f"Recommender score: {article.get('recommender_score')}\n"
                f"Direct evidence sentences: {json.dumps(article.get('direct_evidence_sentences', []))}\n"
                f"MeSH terms: {json.dumps(article.get('mesh_terms', []))}\n"
                f"Abstract: {abstract}"
            )
        text = "\n\n---\n\n".join(parts)

    return {
        "text": text,
        "recommended_articles": recommended,
        "query_logs": query_logs,
        "num_unique_pmids": len(articles_by_pmid),
    }


# =========================
# RDKit helpers
# =========================
def mol_from_smiles(smiles):
    if not smiles:
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def canonicalize(smiles):
    mol = mol_from_smiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else smiles


def morgan_fp(mol, radius=2, n_bits=2048):
    if mol is None:
        return None
    try:
        return AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits).GetFingerprint(mol)
    except Exception:
        return None


def tanimoto_sim(fp1, fp2):
    if fp1 is None or fp2 is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(fp1, fp2))


def get_scaffold_mol(mol):
    if mol is None:
        return None
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return scaffold if scaffold and scaffold.GetNumAtoms() > 0 else None
    except Exception:
        return None


def scaffold_fp(mol, radius=2, n_bits=2048):
    scaffold = get_scaffold_mol(mol)
    if scaffold is None:
        return None
    try:
        return AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits).GetFingerprint(scaffold)
    except Exception:
        return None


def scaffold_smiles(mol):
    scaffold = get_scaffold_mol(mol)
    if scaffold is None:
        return None
    try:
        return Chem.MolToSmiles(scaffold)
    except Exception:
        return None


def get_rdkit_text(smiles):
    mol = mol_from_smiles(smiles)
    if mol is None:
        return "RDKit descriptors unavailable."
    return (
        f"Molecular weight: {Descriptors.MolWt(mol):.2f}\n"
        f"LogP: {Descriptors.MolLogP(mol):.2f}\n"
        f"H-bond donors: {Lipinski.NumHDonors(mol)}\n"
        f"H-bond acceptors: {Lipinski.NumHAcceptors(mol)}\n"
        f"TPSA: {rdMolDescriptors.CalcTPSA(mol):.2f}\n"
        f"Rotatable bonds: {Lipinski.NumRotatableBonds(mol)}\n"
        f"Aromatic rings: {rdMolDescriptors.CalcNumAromaticRings(mol)}"
    )


def get_synonyms_text(smiles):
    global _cache_dirty
    canonical = canonicalize(smiles)
    if canonical not in synonyms_cache:
        synonyms_cache[canonical] = fetch_pubchem(canonical)
        _cache_dirty = True
        time.sleep(0.5)
    entry = synonyms_cache[canonical]
    iupac = entry.get("iupac_name") or "unavailable"
    synonyms = entry.get("synonyms", [])[:20]
    syn_text = "\n".join(synonyms) if synonyms else "unavailable"
    return f"IUPAC name: {iupac}\nSynonyms:\n{syn_text}"


# =========================
# RDKit descriptor similarity
# =========================
# Full set of RDKit descriptors.
ALL_RDKIT_DESCRIPTORS = [name for name, _ in Descriptors._descList]

# Importance weights from feature-importance analysis (e.g. random-forest importances).
# Features not listed get weight 0 in the weighted variant — i.e. weighted similarity
# is computed over only the listed features.
BBBP_IMPORTANCE = {
    "TPSA": 0.032138,
    "VSA_EState3": 0.031665,
    "NumHDonors": 0.027900,
    "EState_VSA10": 0.026113,
    "qed": 0.025392,
    "NumHeteroatoms": 0.024308,
    "NOCount": 0.022267,
    "fr_lactam": 0.020621,
    "PEOE_VSA1": 0.019716,
    "NHOHCount": 0.019076,
}

BACE_IMPORTANCE = {
    "MaxAbsEStateIndex": 0.024057,
    "BertzCT": 0.019624,
    "MinEStateIndex": 0.018013,
    "VSA_EState2": 0.015648,
    "BCUT2D_MRLOW": 0.015599,
    "Chi2v": 0.013459,
    "BCUT2D_LOGPLOW": 0.013035,
    "TPSA": 0.012920,
    "BCUT2D_MWLOW": 0.012515,
}

# Map dataset name to importance dict.
IMPORTANCE_BY_DATASET = {
    "BBBP": BBBP_IMPORTANCE,
    "BACE": BACE_IMPORTANCE,
}

# Cached descriptor-function lookup. Build once.
_DESC_FN_CACHE = dict(Descriptors._descList)


def compute_descriptor_vector(mol, descriptor_names=ALL_RDKIT_DESCRIPTORS):
    """Compute a numeric vector of RDKit descriptors. Returns NaN for any that fail."""
    if mol is None:
        return np.full(len(descriptor_names), np.nan)
    vec = np.zeros(len(descriptor_names))
    for i, name in enumerate(descriptor_names):
        fn = _DESC_FN_CACHE.get(name)
        if fn is None:
            vec[i] = np.nan
            continue
        try:
            v = fn(mol)
            vec[i] = v if (v is not None and np.isfinite(v)) else np.nan
        except Exception:
            vec[i] = np.nan
    return vec


def fit_descriptor_scaler(mols, descriptor_names=ALL_RDKIT_DESCRIPTORS):
    """Fit a StandardScaler on the training pool. Also computes column means for NaN imputation.
    Returns (scaler, col_means, descriptor_names, n_failed)."""
    raw = np.array([compute_descriptor_vector(m, descriptor_names) for m in mols])
    col_means = np.nanmean(raw, axis=0)
    # Replace any all-NaN columns with 0 to avoid scaler errors
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    # Impute NaNs
    for j in range(raw.shape[1]):
        nan_mask = np.isnan(raw[:, j])
        raw[nan_mask, j] = col_means[j]
    # Replace any remaining inf/-inf
    raw = np.where(np.isfinite(raw), raw, 0.0)
    scaler = StandardScaler().fit(raw)
    n_failed = int(np.sum(~np.isfinite(raw)))
    return scaler, col_means, descriptor_names, n_failed


def transform_descriptor_vector(mol, scaler, col_means, descriptor_names,
                                importance_dict=None):
    """Compute, impute, scale, and optionally weight a descriptor vector for one molecule."""
    vec = compute_descriptor_vector(mol, descriptor_names)
    nan_mask = np.isnan(vec)
    vec[nan_mask] = col_means[nan_mask]
    vec = np.where(np.isfinite(vec), vec, 0.0)
    vec = scaler.transform(vec.reshape(1, -1))[0]
    if importance_dict is not None:
        weights = np.array([importance_dict.get(n, 0.0) for n in descriptor_names])
        total = weights.sum()
        if total > 0:
            weights = weights / total
        vec = vec * np.sqrt(weights)
    return vec


def descriptor_similarity(vec1, vec2):
    """Cosine similarity in [0, 1]. Rescales the natural [-1, 1] range so it composes
    cleanly with Tanimoto in the hybrid strategy."""
    if vec1 is None or vec2 is None:
        return 0.0
    n1 = np.linalg.norm(vec1)
    n2 = np.linalg.norm(vec2)
    if n1 == 0 or n2 == 0:
        return 0.0
    sim = float(cosine_similarity(vec1.reshape(1, -1), vec2.reshape(1, -1))[0, 0])
    return (sim + 1.0) / 2.0


# =========================
# Retrieval
# =========================
def build_train_index(train_rows, smiles_col, label_col,
                      descriptor_scaler_unweighted=None,
                      descriptor_scaler_weighted=None,
                      col_means=None,
                      descriptor_names=None,
                      importance_dict=None):
    """Build a training index. If descriptor scalers are provided, cache both unweighted
    and weighted descriptor vectors on each entry so retrieve() doesn't recompute."""
    indexed = []
    for i, row in enumerate(train_rows):
        smiles = row.get(smiles_col, "").strip()
        label = row.get(label_col, None)
        if not label:
            continue
        mol = mol_from_smiles(smiles)
        if mol is None:
            continue
        entry = {
            "train_idx": i, "smiles": smiles, "label": label,
            "morgan_fp": morgan_fp(mol),
            "scaffold_fp": scaffold_fp(mol),
            "scaffold_smiles": scaffold_smiles(mol),
        }
        if descriptor_scaler_unweighted is not None and descriptor_names is not None:
            entry["desc_vec_unweighted"] = transform_descriptor_vector(
                mol, descriptor_scaler_unweighted, col_means, descriptor_names,
                importance_dict=None,
            )
        if descriptor_scaler_weighted is not None and descriptor_names is not None:
            entry["desc_vec_weighted"] = transform_descriptor_vector(
                mol, descriptor_scaler_weighted, col_means, descriptor_names,
                importance_dict=importance_dict,
            )
        indexed.append(entry)
    return indexed


def retrieve(query_smiles, train_index, strategy, k=3,
             alpha=0.5, max_sim=0.9,
             descriptor_scaler_unweighted=None,
             descriptor_scaler_weighted=None,
             col_means=None,
             descriptor_names=None,
             importance_dict=None):
    qmol = mol_from_smiles(query_smiles)
    if qmol is None:
        return []
    query_canonical = canonicalize(query_smiles)
    q_mfp = morgan_fp(qmol)

    # Pre-compute query descriptor vectors only if needed
    q_desc_unweighted = None
    q_desc_weighted = None
    if strategy in ("rdkit_desc_unweighted",) and descriptor_scaler_unweighted is not None:
        q_desc_unweighted = transform_descriptor_vector(
            qmol, descriptor_scaler_unweighted, col_means, descriptor_names,
            importance_dict=None,
        )
    if strategy in ("rdkit_desc_weighted", "hybrid_morgan_desc") and descriptor_scaler_weighted is not None:
        q_desc_weighted = transform_descriptor_vector(
            qmol, descriptor_scaler_weighted, col_means, descriptor_names,
            importance_dict=importance_dict,
        )

    scored = []
    for item in train_index:
        if canonicalize(item["smiles"]) == query_canonical:
            continue

        morgan_score = tanimoto_sim(q_mfp, item["morgan_fp"])
        desc_unw_score = 0.0
        desc_w_score = 0.0

        if q_desc_unweighted is not None:
            desc_unw_score = descriptor_similarity(q_desc_unweighted, item.get("desc_vec_unweighted"))
        if q_desc_weighted is not None:
            desc_w_score = descriptor_similarity(q_desc_weighted, item.get("desc_vec_weighted"))

        if strategy == "morgan":
            score = morgan_score
        elif strategy == "rdkit_desc_unweighted":
            score = desc_unw_score
        elif strategy == "rdkit_desc_weighted":
            score = desc_w_score
        elif strategy == "hybrid_morgan_desc":
            score = alpha * morgan_score + (1 - alpha) * desc_w_score
        else:
            score = morgan_score

        if score >= max_sim:
            continue
        scored.append({
            "train_idx": item["train_idx"], "smiles": item["smiles"], "label": item["label"],
            "score": float(score),
            "morgan_score": float(morgan_score),
            "desc_unweighted_score": float(desc_unw_score),
            "desc_weighted_score": float(desc_w_score),
            "scaffold_smiles": item["scaffold_smiles"],
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def summarize_retrieval(retrieved):
    if not retrieved:
        return {"available": False, "max_similarity": 0.0, "labels": [], "label_consistency": "none"}
    labels = [str(item["label"]) for item in retrieved]
    scores = [float(item["score"]) for item in retrieved]
    if len(set(labels)) == 1:
        consistency = "all_same"
    elif labels.count("1") > labels.count("0"):
        consistency = "majority_1"
    elif labels.count("0") > labels.count("1"):
        consistency = "majority_0"
    else:
        consistency = "tie_or_conflict"
    return {"available": True, "max_similarity": max(scores), "labels": labels, "label_consistency": consistency}


def format_retrieved(retrieved, dataset_name, include_rdkit=False, include_synonyms=False):
    if not retrieved:
        return "No similar molecules retrieved."
    summary = summarize_retrieval(retrieved)
    max_sim = summary["max_similarity"]
    if max_sim < RETRIEVAL_WEAK_SIM_THRESHOLD:
        sim_warning = (
            f"WARNING: Retrieved examples have very low structural similarity "
            f"(max={max_sim:.4f}, threshold={RETRIEVAL_WEAK_SIM_THRESHOLD}). "
            f"These molecules are not close analogues of the query and their labels "
            f"may not be informative. Retrieval is weak evidence here — rely "
            f"primarily on physicochemical properties.\n"
        )
    else:
        sim_warning = ""
    lines = [
        f"Retrieved similar molecules from the {dataset_name.upper()} training set:",
        f"Retrieval summary: max_similarity={max_sim:.4f}; labels={summary['labels']}; label_consistency={summary['label_consistency']}",
    ]
    if sim_warning:
        lines.append(sim_warning)
    for i, ex in enumerate(retrieved, 1):
        entry = [
            f"Example {i}:", f"SMILES: {ex['smiles']}",
            f"Known label: {ex['label']}", f"Similarity score: {ex['score']:.4f}",
        ]
        if include_rdkit:
            entry.append(f"RDKit descriptors:\n{get_rdkit_text(ex['smiles'])}")
        if include_synonyms:
            entry.append(f"Chemical names:\n{get_synonyms_text(ex['smiles'])}")
        lines.append("\n".join(entry))
    return "\n\n".join(lines)


# =========================
# Prompts
# =========================
SYSTEM_ZERO_SHOT = """You are an expert chemist specialised in molecular property prediction.

Given a query molecule and optionally chemical names, RDKit descriptors, and/or structurally similar molecules with known labels, predict the molecular property described.

Return only valid JSON in exactly this format:
{"predicted_label": "0 or 1", "explanation": "two sentences"}

Use only double quotes. Do not output anything outside the JSON."""

SYSTEM_COT = """You are an expert chemist specialised in molecular property prediction.

Given a query molecule and optionally chemical names, RDKit descriptors, and/or structurally similar molecules with known labels, predict the molecular property described.

Think step by step internally about the molecular structure, physicochemical properties, and any retrieved analogues. Do not output your reasoning.

Return only valid JSON in exactly this format:
{"predicted_label": "0 or 1", "explanation": "two sentences"}

Use only double quotes. Do not output anything outside the JSON."""

TOOL_PLANNING_RULES = """
Note: chemical names and synonyms are always looked up automatically and provided to you
before you plan. You do not need to select this.

Available evidence sources to select:

rdkit
  Select this when physicochemical properties such as LogP, TPSA, molecular weight,
  H-bond donors/acceptors, aromaticity, or rotatable bonds may help judge BBB permeability.

retrieval
  Select this when similar labeled molecules would help resolve the prediction, especially for
  unfamiliar, borderline, or structurally complex molecules. At planning time, you do not know
  whether good analogues exist; selecting retrieval means you want example-based evidence.

web_search
  Select this when the molecule is a known named drug or compound and you are uncertain
  whether it crosses the BBB from your own knowledge. A MeSH-guided PubMed search will
  retrieve the most relevant literature on BBB/CNS penetration for the drug, ranked by
  direct evidence sentences, pharmacokinetic MeSH terms, and publication metadata.
  Only useful for known named drugs — skip for novel or unnamed compounds.
"""

STAGE1_SYSTEM = f"""You are an expert chemist specialised in BBB permeability prediction.

You will see the query SMILES and the chemical names already looked up from PubChem.
Based on this, plan what additional evidence sources would help before prediction.

{TOOL_PLANNING_RULES}

Return only valid JSON in exactly this format:
{{
  "rdkit_used": true or false,
  "rdkit_reason": "one sentence explaining whether physicochemical descriptors would help",
  "retrieval_used": true or false,
  "retrieval_reason": "one sentence explaining whether similar labeled examples would help",
  "web_search_used": true or false,
  "web_search_reason": "one sentence explaining whether PubMed literature search would help"
}}

Use only double quotes. Do not output anything outside the JSON."""

SYSTEM_AGENTIC_STAGE2_ZERO_SHOT = """You are an expert chemist specialised in BBB permeability prediction.

You previously selected which evidence sources to use. Now predict whether the query molecule crosses the blood-brain barrier.

Use only the evidence shown in the user prompt. If a tool is marked skipped, do not use it.

When using web_search evidence:
- Only treat it as supporting label 1 if it contains an explicit, direct statement that the compound crosses the blood-brain barrier, penetrates the CNS, or reaches brain/CSF in meaningful concentrations.
- Do not infer or insinuate BBB permeability from indirect mentions such as CNS side effects, neurological clinical use, or general pharmacology. These are not evidence of BBB crossing.
- If the web_search text does not contain a direct BBB/CNS penetration statement, treat it as inconclusive and base your prediction on rdkit and retrieval instead.

Return only valid JSON in exactly this format:
{"predicted_label": "0 or 1", "explanation": "two sentences", "tools_used": ["smiles", "selected tools only"]}

Use only double quotes. Do not output anything outside the JSON."""

SYSTEM_AGENTIC_STAGE2_COT = """You are an expert chemist specialised in BBB permeability prediction.

You previously selected which evidence sources to use. Now predict whether the query molecule crosses the blood-brain barrier.

Use only the evidence shown in the user prompt. If a tool is marked skipped, do not use it.

When using web_search evidence:
- Only treat it as supporting label 1 if it contains an explicit, direct statement that the compound crosses the blood-brain barrier, penetrates the CNS, or reaches brain/CSF in meaningful concentrations.
- Do not infer or insinuate BBB permeability from indirect mentions such as CNS side effects, neurological clinical use, or general pharmacology. These are not evidence of BBB crossing.
- If the web_search text does not contain a direct BBB/CNS penetration statement, treat it as inconclusive and base your prediction on rdkit and retrieval instead.

Return only valid JSON in exactly this format:
{"predicted_label": "0 or 1", "explanation": "two sentences", "reasoning": "brief step-by-step reasoning based only on selected evidence", "tools_used": ["smiles", "selected tools only"]}

Use only double quotes. Do not output anything outside the JSON."""


def get_system_prompt(prompt_type, agentic=False):
    if agentic:
        return SYSTEM_AGENTIC_STAGE2_ZERO_SHOT if prompt_type == "zero_shot" else SYSTEM_AGENTIC_STAGE2_COT
    return SYSTEM_ZERO_SHOT if prompt_type == "zero_shot" else SYSTEM_COT


def build_user_prompt(smiles, task_desc, condition, retrieved_text):
    parts = [f"Task: Predict {task_desc}.\n\nQuery molecule:\nSMILES: {smiles}"]
    if condition.get("use_synonyms", False):
        parts.append(f"\nChemical names:\n{get_synonyms_text(smiles)}")
    if condition.get("use_rdkit", False):
        parts.append(f"\nRDKit descriptors:\n{get_rdkit_text(smiles)}")
    if condition.get("retrieval") is not None:
        parts.append(f"\nRetrieval strategy: {condition['retrieval']}\nTop-k: {TOP_K}\n\n{retrieved_text}")
    return "\n".join(parts)


# =========================
# Inference helpers
# =========================
def _build_text(system_prompt, user_prompt, fmt):
    if fmt == "qwen":
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if fmt == "chat":
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if fmt == "chemdfm":
        return f"[Round 0]\nHuman: {system_prompt}\n\n{user_prompt}\nAssistant:"
    if fmt == "galactica":
        return f"{system_prompt}\n\n{user_prompt}\n\nAnswer:"
    return user_prompt


def run_inference_batch_hf(system_prompt, user_prompts, fmt, max_new_tokens=256):
    texts = [_build_text(system_prompt, user_prompt, fmt) for user_prompt in user_prompts]
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
    input_lengths = model_inputs.attention_mask.sum(dim=1)
    with torch.no_grad():
        kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False, "pad_token_id": tokenizer.pad_token_id}
        if fmt == "qwen":
            kwargs.update({"temperature": None, "top_p": None})
        out = model.generate(**model_inputs, **kwargs)
    results = []
    for i, seq in enumerate(out):
        decoded = tokenizer.decode(seq[input_lengths[i]:], skip_special_tokens=True).strip()
        if fmt == "chemdfm" and "Assistant:" in decoded:
            decoded = decoded.split("Assistant:", 1)[-1].strip()
        results.append(decoded)
    return results


def run_inference_openai_single(system_prompt, user_prompt, max_tokens=256):
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        max_tokens=max_tokens, temperature=0,
    )
    return response.choices[0].message.content.strip()


def run_inference_openai_batch(system_prompt, user_prompts, max_tokens=256):
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(run_inference_openai_single, system_prompt, user_prompt, max_tokens) for user_prompt in user_prompts]
        return [future.result() for future in futures]


def run_inference_batch(system_prompt, user_prompts, max_new_tokens=256):
    fmt = model_cfg["format"]
    if fmt == "openai":
        return run_inference_openai_batch(system_prompt, user_prompts, max_tokens=max_new_tokens)
    return run_inference_batch_hf(system_prompt, user_prompts, fmt, max_new_tokens=max_new_tokens)


# =========================
# JSON parsing
# =========================
def parse_output(text):
    if not text:
        return None
    cleaned = text.strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        candidate = re.sub(r":\s*'([^']*)'", r': "\1"', match.group())
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    return None


def parse_tool_selection(text):
    defaults = {
        "rdkit_used": True, "rdkit_reason": "Parsing failed, RDKit included by default.",
        "retrieval_used": True, "retrieval_reason": "Parsing failed, retrieval included by default.",
        "web_search_used": False, "web_search_reason": "Parsing failed, web_search skipped.",
        "parse_failed": True,
    }
    parsed = parse_output(text)
    if parsed is None:
        return defaults
    return {
        "rdkit_used": bool(parsed.get("rdkit_used", True)),
        "rdkit_reason": str(parsed.get("rdkit_reason", "")),
        "retrieval_used": bool(parsed.get("retrieval_used", True)),
        "retrieval_reason": str(parsed.get("retrieval_reason", "")),
        "web_search_used": bool(parsed.get("web_search_used", False)),
        "web_search_reason": str(parsed.get("web_search_reason", "")),
        "parse_failed": False,
    }


def extract_prediction_fields(model_output):
    parsed = parse_output(model_output)
    if parsed is None:
        return {"predicted_label": None, "explanation": "", "reasoning": "", "tools_used_reported": [], "prediction_parse_failed": True}
    valid_tools = {"smiles", "synonyms", "rdkit", "retrieval", "web_search"}
    tools_used = [tool for tool in parsed.get("tools_used", []) if tool in valid_tools]
    return {
        "predicted_label": parsed.get("predicted_label"),
        "explanation": parsed.get("explanation", ""),
        "reasoning": parsed.get("reasoning", ""),
        "tools_used_reported": tools_used,
        "prediction_parse_failed": False,
    }


# =========================
# Agentic two-stage inference
# =========================
def selected_tools_from_selection(selection):
    tools = ["smiles", "synonyms"]
    if selection.get("rdkit_used", False):
        tools.append("rdkit")
    if selection.get("retrieval_used", False):
        tools.append("retrieval")
    if selection.get("web_search_used", False):
        tools.append("web_search")
    return tools


def build_stage2_user_prompt(smiles, task_desc, selection, syn_text, rdkit_text, retrieval_text, retrieval_summary, web_search_text):
    parts = [
        f"Task: Predict {task_desc}.", "",
        "Query molecule:", f"SMILES: {smiles}", "",
        "Stage 1 evidence plan:", json.dumps(selection, ensure_ascii=False), "",
        "Use only the selected evidence below. Skipped evidence is provided only as a note and should not be used.",
    ]
    parts.append(f"\n[SELECTED TOOL: synonyms]\n{syn_text}")

    if selection.get("rdkit_used", False):
        parts.append(f"\n[SELECTED TOOL: rdkit]\n{rdkit_text}")
    else:
        parts.append(f"\n[SKIPPED TOOL: rdkit]\nReason: {selection.get('rdkit_reason', 'not requested')}")

    if selection.get("retrieval_used", False):
        parts.append(f"\n[SELECTED TOOL: retrieval]\n{retrieval_text}")
        max_sim = retrieval_summary.get("max_similarity", 0.0)
        if max_sim >= RETRIEVAL_WEAK_SIM_THRESHOLD:
            parts.append(
                "\nWhen using retrieval, consider both similarity and label agreement. "
                "If retrieved examples are low-similarity or conflicting, retrieval is weak evidence."
            )
    else:
        parts.append(f"\n[SKIPPED TOOL: retrieval]\nReason: {selection.get('retrieval_reason', 'not requested')}")
        parts.append(f"Retrieval summary not used for prediction: {json.dumps(retrieval_summary)}")

    if selection.get("web_search_used", False):
        parts.append(f"\n[SELECTED TOOL: web_search]\n{web_search_text}")
    else:
        parts.append(f"\n[SKIPPED TOOL: web_search]\nReason: {selection.get('web_search_reason', 'not requested')}")

    return "\n".join(parts)


def run_agentic_two_stage(smiles, task_desc, retrieved_list, dataset_name, system_prompt_stage2):
    syn_text = get_synonyms_text(smiles)
    rdkit_text = get_rdkit_text(smiles)
    retrieval_text = format_retrieved(retrieved_list, dataset_name)
    retrieval_summary = summarize_retrieval(retrieved_list)

    stage1_user = (
        f"Task: Predict {task_desc}.\n\n"
        f"Query molecule SMILES: {smiles}\n\n"
        f"Chemical names (always provided):\n{syn_text}\n\n"
        "Based on the SMILES and the chemical names above, plan what additional evidence "
        "sources would help before prediction. If the molecule is a known named drug and you "
        "are uncertain about its BBB permeability from memory, select web_search. "
        "Output only the JSON evidence plan."
    )

    stage1_raw = run_inference_batch(STAGE1_SYSTEM, [stage1_user], max_new_tokens=512)[0]
    tool_selection = parse_tool_selection(stage1_raw)
    tools_selected = selected_tools_from_selection(tool_selection)

    web_search_text = ""
    wikipedia_used = False
    pubmed_fallback_used = False
    pubmed_query_logs = []
    pubmed_num_unique_pmids = 0
    pubmed_recommended_articles = []

    if tool_selection.get("web_search_used", False):
        drug_name = extract_drug_name(syn_text)
        print(f"      [web_search] Running PubMed recommender for: '{drug_name}'")
        pubmed_result = get_web_search_text(syn_text, smiles)
        web_search_text = pubmed_result["text"]
        pubmed_query_logs = pubmed_result.get("query_logs", [])
        pubmed_num_unique_pmids = pubmed_result.get("num_unique_pmids", 0)
        pubmed_recommended_articles = pubmed_result.get("recommended_articles", [])

    stage2_user = build_stage2_user_prompt(
        smiles=smiles, task_desc=task_desc, selection=tool_selection,
        syn_text=syn_text, rdkit_text=rdkit_text,
        retrieval_text=retrieval_text, retrieval_summary=retrieval_summary,
        web_search_text=web_search_text,
    )

    stage2_raw = run_inference_batch(system_prompt_stage2, [stage2_user], max_new_tokens=1024)[0]
    prediction_fields = extract_prediction_fields(stage2_raw)

    return {
        "stage1_prompt": stage1_user,
        "stage1_raw": stage1_raw,
        "tool_selection": tool_selection,
        "tools_selected": tools_selected,
        "stage2_prompt": stage2_user,
        "stage2_raw": stage2_raw,
        "prediction_fields": prediction_fields,
        "retrieval_summary": retrieval_summary,
        "web_search_text": web_search_text,
        "wikipedia_used": wikipedia_used,
        "pubmed_fallback_used": pubmed_fallback_used,
        "pubmed_query_logs": pubmed_query_logs,
        "pubmed_num_unique_pmids": pubmed_num_unique_pmids,
        "pubmed_recommended_articles": pubmed_recommended_articles,
    }


# =========================
# Main loop
# =========================
def main():
    for model_name in MODELS_TO_RUN:
        print(f"\n{'#' * 60}\nMODEL: {model_name}\n{'#' * 60}")
        load_model(model_name)

        for dataset_name, ds_cfg in DATASET_CONFIGS.items():
            print(f"\n{'=' * 60}\nDataset: {dataset_name}\n{'=' * 60}")
            train_data = load_csv(ds_cfg["train_path"])
            test_data = load_csv(ds_cfg["test_path"])
            smiles_col = ds_cfg["smiles_col"]
            label_col = ds_cfg["label_col"]
            task_desc = ds_cfg["task_desc"]

            combined_data = train_data + b3db_data if dataset_name == "BBBP" else train_data
            importance_dict = IMPORTANCE_BY_DATASET.get(dataset_name)

            # Decide whether we need descriptor-based similarity for any active condition.
            any_descriptor_strategy = any(
                c.get("retrieval") in ("rdkit_desc_unweighted", "rdkit_desc_weighted", "hybrid_morgan_desc")
                for c in CONDITIONS
            )

            descriptor_scaler_unweighted = None
            descriptor_scaler_weighted = None
            col_means = None
            descriptor_names = None

            if any_descriptor_strategy:
                if importance_dict is None:
                    raise RuntimeError(
                        f"No importance dict for dataset '{dataset_name}'. "
                        f"Cannot run descriptor-based similarity strategies without one."
                    )
                # Restrict descriptor computation to the task-specific top features.
                # Features outside the importance dict get weight 0 and contribute nothing
                # to the similarity, so computing all ~200 RDKit descriptors is wasteful.
                # Math is identical; this is ~20x faster at index-build time.
                top_feature_names = list(importance_dict.keys())
                print(f"  Fitting RDKit descriptor scaler on training pool ({len(top_feature_names)} features)...")
                train_mols = []
                for row in combined_data:
                    smi = row.get(smiles_col, "").strip()
                    if not smi or row.get(label_col, None) in (None, ""):
                        continue
                    m = mol_from_smiles(smi)
                    if m is not None:
                        train_mols.append(m)
                print(f"  Parsed {len(train_mols)} molecules.")
                descriptor_scaler_weighted, col_means, descriptor_names, n_failed = fit_descriptor_scaler(
                    train_mols, descriptor_names=top_feature_names
                )
                print(f"  Descriptor scaler ready ({len(descriptor_names)} features, {n_failed} failed values imputed).")

            print("  Building retrieval index...")
            train_index = build_train_index(
                combined_data, smiles_col, label_col,
                descriptor_scaler_weighted=descriptor_scaler_weighted,
                col_means=col_means,
                descriptor_names=descriptor_names,
                importance_dict=importance_dict,
            )
            print(f"  Index: {len(train_index)} molecules")

            valid_examples = [
                (idx, ex) for idx, ex in enumerate(test_data)
                if ex.get(smiles_col, "").strip() and ex.get(label_col, None) not in (None, "")
            ]
            skipped = len(test_data) - len(valid_examples)

            if ERROR_IDS is not None:
                valid_examples = [(idx, ex) for idx, ex in valid_examples if idx in ERROR_IDS]
                print(f"  ERROR_IDS mode: running on {len(valid_examples)} error cases: {sorted(ERROR_IDS)}")
            elif TEST_LIMIT is not None:
                valid_examples = valid_examples[:TEST_LIMIT]
                print(f"  TEST_LIMIT enabled: using first {len(valid_examples)} valid examples")

            for condition in CONDITIONS:
                cond_name = condition["name"]
                is_agentic = condition.get("agentic", False)

                for prompt_type in PROMPT_TYPES:
                    suffix = "_errors" if ERROR_IDS is not None else ""
                    out_name = f"{model_short}_{dataset_name}_{cond_name}_{prompt_type}{suffix}.jsonl"
                    out_path = os.path.join(OUTPUT_DIR, out_name)

                    if os.path.exists(out_path):
                        print(f"  [SKIP] {out_name} already exists")
                        continue

                    print(f"\n    Condition: {cond_name} | Prompt: {prompt_type} | Agentic: {is_agentic}")
                    system_prompt = get_system_prompt(prompt_type, agentic=is_agentic)
                    final_outputs = []
                    batch_meta = []

                    for idx, example in valid_examples:
                        smiles = example.get(smiles_col, "").strip()
                        true_label = example.get(label_col, None)
                        retrieved = []
                        if condition.get("retrieval") is not None:
                            retrieved = retrieve(
                                query_smiles=smiles, train_index=train_index,
                                strategy=condition["retrieval"], k=TOP_K,
                                alpha=HYBRID_ALPHA, max_sim=MAX_SIM,
                                descriptor_scaler_unweighted=descriptor_scaler_unweighted,
                                descriptor_scaler_weighted=descriptor_scaler_weighted,
                                col_means=col_means,
                                descriptor_names=descriptor_names,
                                importance_dict=importance_dict,
                            )
                        retrieved_text = format_retrieved(
                            retrieved, dataset_name,
                            include_rdkit=condition.get("enrich_rdkit", False),
                            include_synonyms=condition.get("enrich_synonyms", False),
                        )
                        user_prompt = None if is_agentic else build_user_prompt(smiles, task_desc, condition, retrieved_text)
                        batch_meta.append({
                            "id": idx, "smiles": smiles, "true_label": true_label,
                            "retrieved": retrieved, "retrieved_text": retrieved_text, "user_prompt": user_prompt,
                        })

                    if is_agentic:
                        for i, meta in enumerate(batch_meta):
                            agentic_result = run_agentic_two_stage(
                                smiles=meta["smiles"], task_desc=task_desc,
                                retrieved_list=meta["retrieved"], dataset_name=dataset_name,
                                system_prompt_stage2=system_prompt,
                            )
                            prediction_fields = agentic_result["prediction_fields"]
                            final_outputs.append({
                                "id": meta["id"], "smiles": meta["smiles"], "true_label": meta["true_label"],
                                "dataset": dataset_name, "assay": label_col,
                                "condition": cond_name, "prompt_type": prompt_type,
                                "retrieval_strategy": condition.get("retrieval"),
                                "top_k": TOP_K if condition.get("retrieval") else None,
                                "retrieved_examples": meta["retrieved"],
                                "retrieval_summary": agentic_result["retrieval_summary"],
                                "stage1_prompt": agentic_result["stage1_prompt"],
                                "stage1_raw": agentic_result["stage1_raw"],
                                "tool_selection": agentic_result["tool_selection"],
                                "tools_selected": agentic_result["tools_selected"],
                                "stage2_prompt": agentic_result["stage2_prompt"],
                                "model_output": agentic_result["stage2_raw"],
                                "predicted_label": prediction_fields["predicted_label"],
                                "explanation": prediction_fields["explanation"],
                                "reasoning": prediction_fields["reasoning"],
                                "tools_used_reported": prediction_fields["tools_used_reported"],
                                "prediction_parse_failed": prediction_fields["prediction_parse_failed"],
                                "web_search_text": agentic_result.get("web_search_text", ""),
                                "wikipedia_used": agentic_result.get("wikipedia_used", False),
                                "pubmed_fallback_used": agentic_result.get("pubmed_fallback_used", False),
                                "pubmed_query_logs": agentic_result.get("pubmed_query_logs", []),
                                "pubmed_num_unique_pmids": agentic_result.get("pubmed_num_unique_pmids", 0),
                                "pubmed_recommended_articles": agentic_result.get("pubmed_recommended_articles", []),
                            })
                            if (i + 1) % 10 == 0:
                                print(f"      {i + 1}/{len(batch_meta)} done")
                            _save_cache()

                    else:
                        for batch_start in range(0, len(batch_meta), BATCH_SIZE):
                            batch = batch_meta[batch_start:batch_start + BATCH_SIZE]
                            user_prompts = [item["user_prompt"] for item in batch]
                            model_outputs = run_inference_batch(system_prompt, user_prompts, max_new_tokens=256)
                            for meta, model_output in zip(batch, model_outputs):
                                prediction_fields = extract_prediction_fields(model_output)
                                final_outputs.append({
                                    "id": meta["id"], "smiles": meta["smiles"], "true_label": meta["true_label"],
                                    "dataset": dataset_name, "assay": label_col,
                                    "condition": cond_name, "prompt_type": prompt_type,
                                    "retrieval_strategy": condition.get("retrieval"),
                                    "top_k": TOP_K if condition.get("retrieval") else None,
                                    "retrieved_examples": meta["retrieved"],
                                    "retrieval_summary": summarize_retrieval(meta["retrieved"]),
                                    "model_output": model_output,
                                    "predicted_label": prediction_fields["predicted_label"],
                                    "explanation": prediction_fields["explanation"],
                                    "reasoning": prediction_fields["reasoning"],
                                    "tools_used_reported": prediction_fields["tools_used_reported"],
                                    "prediction_parse_failed": prediction_fields["prediction_parse_failed"],
                                    "tool_selection": {}, "tools_selected": [],
                                    "stage1_raw": "", "stage2_prompt": "",
                                    "web_search_text": "", "wikipedia_used": False,
                                    "pubmed_fallback_used": False, "pubmed_query_logs": [],
                                    "pubmed_num_unique_pmids": 0, "pubmed_recommended_articles": [],
                                })
                            done = min(batch_start + BATCH_SIZE, len(batch_meta))
                            print(f"      {done}/{len(batch_meta)} done")
                            _save_cache()

                    with open(out_path, "w", encoding="utf-8") as f:
                        for row in final_outputs:
                            f.write(json.dumps(row) + "\n")
                    _save_cache()
                    print(f"      Saved {len(final_outputs)} rows (skipped {skipped}) -> {out_name}")

        unload_model()
        print(f"\nAll conditions complete for model: {model_name}")

    print(f"\n{'#' * 60}\nAll models complete.\n{'#' * 60}")


if __name__ == "__main__":
    main()