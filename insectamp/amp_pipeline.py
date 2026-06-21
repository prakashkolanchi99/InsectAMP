#!/usr/bin/env python3
"""
InsectAMP command-line prediction pipeline.

This pipeline screens protein or peptide FASTA sequences for candidate insect
antimicrobial peptides using a trained ensemble of deep-learning and
machine-learning models. The trained model-weight files are provided in the
companion InsectAMP-model-weights repository.

Typical use:
    insectamp -i input.fasta -m /path/to/InsectAMP-model-weights -o results --no-esm

Model files required:
    lgb_final.joblib, dnn_final.keras, dcnn_final.keras, transformer_final.keras,
    pca_emb.joblib, scaler.joblib, iforest.joblib

Model directory environment variable:
    export INSECTAMP_MODEL_DIR=/path/to/InsectAMP-model-weights
"""

import os
import re
import sys
import argparse
import logging
import datetime
from pathlib import Path
try:
    from importlib.resources import files as resource_files
except Exception:
    resource_files = None

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.Align import substitution_matrices
from Bio import pairwise2
from Bio.SeqUtils.ProtParam import ProteinAnalysis

import joblib

# Optional imports handled gracefully
try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    from imblearn.over_sampling import SMOTE
except Exception:
    SMOTE = None

try:
    import logomaker
except Exception:
    logomaker = None

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("AMP_Fixed")

# Constants
STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"
MIN_LEN = 10
MAX_LEN = 100
MIN_CHARGE = 2
MIN_HYDROPHOBIC_RATIO = 0.3
MAX_INSTABILITY = 45
SEED = 42

MODEL_FILES = [
    "lgb_final.joblib",
    "dnn_final.keras",
    "dcnn_final.keras",
    "transformer_final.keras",
    "pca_emb.joblib",
    "scaler.joblib",
    "iforest.joblib"
]


def _contains_required_models(path: Path) -> bool:
    return path.is_dir() and all((path / f).exists() for f in MODEL_FILES)


def resolve_model_dir(model_dir: str | None = "auto") -> str:
    """Resolve the InsectAMP model-weight directory.

    Priority:
    1. explicit -m/--models argument
    2. INSECTAMP_MODEL_DIR environment variable
    3. packaged insectamp/models directory, if a local build bundles the models
    """
    if model_dir and str(model_dir).lower() != "auto":
        p = Path(model_dir).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Model directory does not exist: {p}")
        if not _contains_required_models(p):
            missing = [f for f in MODEL_FILES if not (p / f).exists()]
            raise FileNotFoundError(f"Model directory is incomplete: {p}. Missing: {missing}")
        return str(p)

    candidates = []
    env_dir = os.environ.get("INSECTAMP_MODEL_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser().resolve())
    if resource_files is not None:
        try:
            candidates.append(Path(str(resource_files("insectamp").joinpath("models"))))
        except Exception:
            pass
    candidates.append(Path(__file__).resolve().parent / "models")

    for p in candidates:
        if _contains_required_models(p):
            return str(p)

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "InsectAMP model weights were not found. "
        "Download the companion InsectAMP-model-weights repository, then either set "
        "INSECTAMP_MODEL_DIR=/path/to/InsectAMP-model-weights or provide "
        "-m /path/to/InsectAMP-model-weights. "
        f"Searched: {searched}"
    )

INSECT_AMPS = {
    "Cecropin_A": "KWKLFKKIEKVGQNIRDGIIKAGPAVAVLGEAKAL",
    "Melittin": "GIGAVLKVLTTGLPALISWIKRKRQQ",
    "Defensin": "ATCDLLSFGTGINHSACAAHCLLRGNRGGYCNGKAQVCICTR",
    "Drosocin": "GKPRPYSPRPTSHPRPIRV",
    "Apidaecin": "GNNRPVYIPQPRPPHPRL",
    "Drosomycin": "DCLSGRYKGPCAVWDNETCRRVCKEEGRSSGHCSPSLKCWCEGC",
    "Ponericin_G1": "GWKDWAKKAGGWLKKKGPGMAKAALKAAMQ",
    "Ponericin_W1": "WLGSALKIGAKLLPSVVGLFKKKKQ",
    "Metchnikowin": "HRHEGPIFNTRPSPFNPNEPRPGPIY",
    "Attacin": "AGALTINSDGTSGAVVKVPI"
}

# ----------------------- Utilities -----------------------
def clean_sequence(seq: str) -> str:
    return ''.join(aa for aa in seq.upper() if aa in STANDARD_AAS)

def hydrophobic_ratio(seq: str) -> float:
    hydrophobic_aas = "AVILMFWY"
    return sum(1 for aa in seq if aa in hydrophobic_aas) / max(len(seq), 1) if seq else 0.0

def calculate_amphipathicity(seq: str, window: int = 11) -> float:
    eisenberg = {'A': 0.62, 'R': -2.53, 'N': -0.78, 'D': -0.90, 'C': 0.29,
                 'Q': -0.85, 'E': -0.74, 'G': 0.48, 'H': -0.40, 'I': 1.38,
                 'L': 1.06, 'K': -1.50, 'M': 0.64, 'F': 1.19, 'P': 0.12,
                 'S': -0.18, 'T': -0.05, 'W': 0.81, 'Y': 0.26, 'V': 1.08}
    seq = seq.upper()
    if len(seq) < window:
        return 0.0
    max_var = 0.0
    for i in range(len(seq) - window + 1):
        vals = [eisenberg.get(aa, 0.0) for aa in seq[i:i+window]]
        v = float(np.var(vals))
        if v > max_var:
            max_var = v
    return max_var

def motif_score(seq: str, motifs: list) -> float:
    s = clean_sequence(seq)
    score = 0
    for motif in motifs:
        pattern = motif.replace("X", ".").replace("I", "[IV]")
        if re.search(pattern, s):
            score += 1
    return min(score / 3.0, 1.0)

def find_motifs(seq: str, motifs: list) -> list:
    s = clean_sequence(seq)
    return [m for m in motifs if re.search(m.replace("X", "."), s)]

def find_domains(seq: str, domains: list) -> list:
    s = clean_sequence(seq)
    return [d for d in domains if re.search(d, s)]

def create_amp_database(output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    records = [SeqRecord(Seq(seq), id=name, description="Known insect AMP") for name, seq in INSECT_AMPS.items()]
    path = os.path.join(output_dir, "insect_amp_database.fasta")
    SeqIO.write(records, path, "fasta")
    return path

def create_sequence_logo(sequences: list, output_path: str):
    if not sequences:
        return
    if logomaker is None:
        with open(output_path.replace(".png", ".txt"), "w") as fh:
            fh.write("\n".join(sequences))
        return
    max_len = max(len(s) for s in sequences)
    pwm = np.zeros((max_len, len(STANDARD_AAS)))
    aa_index = {aa: i for i, aa in enumerate(STANDARD_AAS)}
    for seq in sequences:
        s = clean_sequence(seq)
        for j, aa in enumerate(s):
            if j < max_len and aa in aa_index:
                pwm[j, aa_index[aa]] += 1
    pwm = pwm / np.sum(pwm, axis=1, keepdims=True)
    logo_df = pd.DataFrame(pwm, columns=list(STANDARD_AAS))
    plt.figure(figsize=(min(20, max_len / 2 + 2), 4))
    logomaker.Logo(logo_df, color_scheme='chemistry')
    plt.title("Sequence logo")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

# ----------------------- Feature calc -----------------------
def calculate_features(seq: str):
    s = clean_sequence(seq)
    if len(s) < MIN_LEN:
        return None
    try:
        an = ProteinAnalysis(s)
        length = len(s)
        mw = an.molecular_weight()
        instability = an.instability_index()
        aa_comp = an.amino_acids_percent if hasattr(an, "amino_acids_percent") else an.get_amino_acids_percent()
        aa_values = [aa_comp.get(aa, 0.0) for aa in STANDARD_AAS]
        charge = an.charge_at_pH(7.0)
        pI = an.isoelectric_point()
        helix, turn, sheet = an.secondary_structure_fraction()
        hydro = hydrophobic_ratio(s)
        amph = calculate_amphipathicity(s)
        cysteines = s.count("C")
        features = [length, mw, instability, charge, pI, helix, turn, sheet, hydro, amph, cysteines] + aa_values
        return np.array(features, dtype=float)
    except Exception as e:
        logger.warning("feature calc error: %s", str(e))
        return None

# ----------------------- ESM helpers (optional) -----------------------
def load_esm_model():
    try:
        import esm, torch
        model, alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
        batch_converter = alphabet.get_batch_converter()
        model.eval()
        if torch.cuda.is_available():
            model = model.cuda()
        return batch_converter, model
    except Exception as e:
        logger.info("ESM not available: %s", str(e))
        return None, None

def batch_esm_embeddings(sequences: list, tokenizer, model, batch_size: int = 8):
    if tokenizer is None or model is None:
        return np.zeros((len(sequences), 1280))
    import torch
    all_emb = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i + batch_size]
        labels = [f"seq_{j}" for j in range(len(batch))]
        data = list(zip(labels, batch))
        tokens = tokenizer(data)[2]
        device = next(model.parameters()).device
        tokens = tokens.to(device)
        with torch.no_grad():
            results = model(tokens, repr_layers=[33])
            emb = results["representations"][33]
        pooled = emb.mean(dim=1).cpu().numpy()
        all_emb.append(pooled)
        del tokens, emb, results
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return np.vstack(all_emb) if len(all_emb) else np.zeros((len(sequences), 1280))

# ----------------------- Motifs/domains -----------------------
def extract_insect_motifs():
    return ["GIGAV", "KWKLFKK", "ATCDLLS", "GNNRPVYIP", "DCLSGRYKG", "GKPRPY", "GWKDWA", "WLGSAL", "HRHEGP", "AGALTI"]

def extract_domain_patterns():
    return [r"C.{15,40}C.{3,5}C.{5,10}C", r"G.{2,5}H.{5,15}H.{3,7}H", r"K.{3,7}K.{2,5}K.{3,7}K", r"R.{3,7}R.{2,5}R.{3,7}R"]

# ----------------------- Enhanced filtering -----------------------
def filter_candidates_by_similarity(candidates, min_similarity=0.1):
    return [c for c in candidates if c.get("blast_similarity", 0.0) >= min_similarity]

def filter_unique_proteins(candidates):
    groups = {}
    for c in candidates:
        pid = c.get("protein_id", "unknown")
        groups.setdefault(pid, []).append(c)
    out = []
    for pid, items in groups.items():
        best = max(items, key=lambda x: (x.get("confidence", 0.0), x.get("blast_similarity", 0.0)))
        out.append(best)
    return out

def filter_by_physicochemical_properties(candidates, min_charge=MIN_CHARGE, min_hydro=MIN_HYDROPHOBIC_RATIO, max_instability=MAX_INSTABILITY, min_amph=0.35):
    filtered = []
    for c in candidates:
        try:
            seq = clean_sequence(c["peptide"])
            an = ProteinAnalysis(seq)
            charge = an.charge_at_pH(7.0)
            hydro = hydrophobic_ratio(seq)
            inst = an.instability_index()
            amph = calculate_amphipathicity(seq)
            L = len(seq)
            if (charge >= min_charge and hydro >= min_hydro and 8 <= L <= 60 and inst <= max_instability and amph >= min_amph):
                filtered.append(c)
        except Exception:
            continue
    return filtered

def apply_enhanced_filtering(high_results, low_results, max_candidates=150):
    logger.info("Applying enhanced filtering (similarity -> unique -> physchem)")
    high = filter_candidates_by_similarity(high_results, min_similarity=0.1)
    low = filter_candidates_by_similarity(low_results, min_similarity=0.1)
    logger.info("After similarity filter: %d high, %d low", len(high), len(low))
    high = filter_unique_proteins(high)
    low = filter_unique_proteins(low)
    logger.info("After protein-unique: %d high, %d low", len(high), len(low))
    high = filter_by_physicochemical_properties(high)
    low = filter_by_physicochemical_properties(low)
    logger.info("After physchem filter: %d high, %d low", len(high), len(low))
    high.sort(key=lambda x: x.get("confidence", 0.0), reverse=True)
    low.sort(key=lambda x: x.get("confidence", 0.0), reverse=True)
    if len(high) > max_candidates:
        high = high[:max_candidates]
    if len(low) > max_candidates:
        low = low[:max_candidates]
    logger.info("After limiting: %d high, %d low", len(high), len(low))
    return high, low

# ----------------------- Encoding helpers -----------------------
def prepare_sequences_onehot(sequences, max_length=100):
    aa_to_int = {aa: i for i, aa in enumerate(STANDARD_AAS)}
    encoded = np.zeros((len(sequences), max_length, len(STANDARD_AAS)))
    for i, seq in enumerate(sequences):
        s = seq[:max_length].ljust(max_length, "X")
        for j, aa in enumerate(s):
            if aa in aa_to_int:
                encoded[i, j, aa_to_int[aa]] = 1
    return encoded

# ----------------------- BLAST-like similarity -----------------------
def blast_validation(seq, database_path):
    try:
        best_score = 0.0
        best_id = ""
        matrix = substitution_matrices.load("BLOSUM62")
        for record in SeqIO.parse(database_path, "fasta"):
            target = str(record.seq)
            alignments = pairwise2.align.globalds(seq, target, matrix, -10, -0.5)
            if alignments:
                sc = alignments[0][2]
                if sc > best_score:
                    best_score = sc
                    best_id = record.id
        normalized = best_score / max(len(seq), 1)
        return normalized, best_id
    except Exception as e:
        logger.warning("BLAST validation error: %s", str(e))
        return 0.0, ""

# ----------------------- Main pipeline -----------------------
def run_prediction(input_fasta, model_dir, output_dir, use_esm=True, verbose=True):
    os.makedirs(output_dir, exist_ok=True)
    model_dir = resolve_model_dir(model_dir)

    try:
        import tensorflow as tf
    except ImportError as e:
        raise ImportError(
            "TensorFlow is required to load the .keras models. "
            "Create the Conda environment with: conda env create -f environment.yml"
        ) from e

    # Check model files
    missing = [f for f in MODEL_FILES if not os.path.exists(os.path.join(model_dir, f))]
    if missing:
        raise FileNotFoundError(f"Missing model files in {model_dir}: {missing}")
    logger.info("Loading pretrained models from %s", model_dir)
    models = {
        "lgb": joblib.load(os.path.join(model_dir, "lgb_final.joblib")),
        "dnn": tf.keras.models.load_model(os.path.join(model_dir, "dnn_final.keras")),
        "dcnn": tf.keras.models.load_model(os.path.join(model_dir, "dcnn_final.keras")),
        "transformer": tf.keras.models.load_model(os.path.join(model_dir, "transformer_final.keras")),
        "pca": joblib.load(os.path.join(model_dir, "pca_emb.joblib")),
        "scaler": joblib.load(os.path.join(model_dir, "scaler.joblib")),
        "iforest": joblib.load(os.path.join(model_dir, "iforest.joblib")),
    }

    motifs = extract_insect_motifs()
    domains = extract_domain_patterns()
    amp_db = create_amp_database(output_dir)

    tokenizer, esm_model = (None, None)
    if use_esm:
        tokenizer, esm_model = load_esm_model()

    records = list(SeqIO.parse(input_fasta, "fasta"))
    logger.info("Loaded %d records from %s", len(records), input_fasta)

    # Candidate protein selection (motif/domain + physchem)
    candidate_proteins = []
    for rec in records:
        seq = str(rec.seq)
        pid = rec.id.split("|")[0]
        if len(seq) < 30 or len(seq) > 500:
            continue
        motif_count = sum(1 for m in motifs if re.search(m.replace("X", "."), seq))
        domain_count = sum(1 for d in domains if re.search(d, seq))
        if motif_count >= 2 or domain_count >= 1:
            try:
                cs = clean_sequence(seq)
                an = ProteinAnalysis(cs)
                charge = an.charge_at_pH(7)
                hydro = hydrophobic_ratio(cs)
                if charge >= 3 and hydro >= 0.3:
                    candidate_proteins.append({"protein_id": pid, "sequence": seq})
            except Exception:
                continue

    logger.info("Candidate proteins after motif/domain/physchem filter: %d", len(candidate_proteins))

    # Fallback scanning if none found
    if not candidate_proteins:
        logger.info("No proteins passed motif/domain filter; applying fallback scanning")
        for rec in records:
            seq = str(rec.seq)
            if "GIGAV" in seq or "WIKRKR" in seq:
                for m in re.finditer(r"GIGAV|WIKRKR", seq):
                    start = max(0, m.start() - 30)
                    end = min(len(seq), m.end() + 30)
                    region = seq[start:end]
                    if MIN_LEN <= len(region) <= MAX_LEN:
                        candidate_proteins.append({"protein_id": rec.id.split("|")[0], "sequence": region})

    # Extract peptides from candidate proteins
    all_candidates = []
    for prot in candidate_proteins:
        seq = prot["sequence"]
        pid = prot["protein_id"]
        motif_pos = []
        for motif in motifs:
            for mt in re.finditer(motif.replace("X", "."), seq):
                motif_pos.append(mt.start())
        if motif_pos:
            motif_pos.sort()
            clusters = []
            cur = [motif_pos[0]]
            for p in motif_pos[1:]:
                if p - cur[-1] <= 50:
                    cur.append(p)
                else:
                    clusters.append(cur)
                    cur = [p]
            if cur:
                clusters.append(cur)
            for cl in clusters:
                s = max(0, min(cl) - 30)
                e = min(len(seq), max(cl) + 30)
                region = seq[s:e]
                if MIN_LEN <= len(region) <= MAX_LEN:
                    try:
                        ca = clean_sequence(region)
                        analysis = ProteinAnalysis(ca)
                        charge = analysis.charge_at_pH(7)
                        hydro = hydrophobic_ratio(ca)
                        if (charge >= MIN_CHARGE and hydro >= MIN_HYDROPHOBIC_RATIO and analysis.instability_index() <= MAX_INSTABILITY):
                            all_candidates.append({"peptide": region, "protein_id": pid, "start": s})
                    except Exception:
                        continue
        else:
            for d in domains:
                for match in re.finditer(d, seq):
                    s = max(0, match.start() - 20)
                    e = min(len(seq), match.end() + 20)
                    region = seq[s:e]
                    if MIN_LEN <= len(region) <= MAX_LEN:
                        all_candidates.append({"peptide": region, "protein_id": pid, "start": s})

    logger.info("Extracted %d candidate peptides", len(all_candidates))

    # AMPA-length validation
    valid_candidates = []
    for cand in all_candidates:
        pep = cand["peptide"]
        try:
            an = ProteinAnalysis(clean_sequence(pep))
            if len(pep) >= MIN_LEN:
                valid_candidates.append(cand)
        except Exception:
            continue

    logger.info("AMPA validation retained %d candidates", len(valid_candidates))

    # Compute features and motif scores
    candidate_seqs = [c["peptide"] for c in valid_candidates]
    features = []
    motif_scores = []
    for s in candidate_seqs:
        f = calculate_features(s)
        if f is None:
            f = np.zeros(11 + len(STANDARD_AAS))
        features.append(f)
        motif_scores.append(motif_score(s, motifs))
    features = np.vstack(features) if len(features) else np.zeros((0, 11 + len(STANDARD_AAS)))
    motif_scores = np.array(motif_scores).reshape(-1, 1) if len(motif_scores) else np.zeros((0, 1))

    # ESM embeddings (optional)
    if tokenizer is not None and esm_model is not None and len(candidate_seqs):
        try:
            esm_emb = batch_esm_embeddings(candidate_seqs, tokenizer, esm_model, batch_size=8)
        except Exception as e:
            logger.info("ESM embedding failed: %s", str(e))
            esm_emb = np.zeros((len(candidate_seqs), 1280))
    else:
        esm_emb = np.zeros((len(candidate_seqs), 1280))

    # Combine features
    X = np.hstack([features, motif_scores, esm_emb]) if len(candidate_seqs) else np.zeros((0, 1))
    if X.shape[0] == 0:
        logger.info("No candidates to score. Exiting.")
        return

    # PCA, scaling, anomaly detection
    pca = models["pca"]; scaler = models["scaler"]; iforest = models["iforest"]
    X_pca = pca.transform(X)
    X_scaled = scaler.transform(X_pca)
    anomalies = iforest.predict(X_scaled)  # 1 = inlier, -1 = outlier
    keep_idx = np.where(anomalies == 1)[0]
    final_seqs = [candidate_seqs[i] for i in keep_idx]
    final_candidates = [valid_candidates[i] for i in keep_idx]
    final_features = X_scaled[keep_idx]

    logger.info("After anomaly filtering (IsolationForest): %d candidates", len(final_seqs))

    # Model predictions
    lgb_preds = models["lgb"].predict(final_features)
    dnn_preds = models["dnn"].predict(final_features, batch_size=32).flatten()
    dcnn_input = prepare_sequences_onehot(final_seqs)
    dcnn_preds = models["dcnn"].predict(dcnn_input, batch_size=32).flatten()
    transformer_input = prepare_sequences_onehot(final_seqs)
    transformer_preds = models["transformer"].predict(transformer_input, batch_size=32).flatten()
    ensemble = (lgb_preds + dnn_preds + dcnn_preds + transformer_preds) / 4.0

    # Initial classification
    threshold = 0.5
    high_idx = np.where(ensemble >= threshold)[0]
    low_idx = np.where((ensemble >= 0.2) & (ensemble < threshold))[0]

    high_results = []
    low_results = []

    # Attach BLAST similarity and descriptors (used by enhanced filtering)
    for idx in high_idx:
        seq = final_seqs[idx]; cand = final_candidates[idx]; ca = clean_sequence(seq); an = ProteinAnalysis(ca)
        blast_score, blast_match = blast_validation(seq, amp_db)
        high_results.append({
            "peptide": seq,
            "protein_id": cand.get("protein_id", ""),
            "start": cand.get("start", -1),
            "length": len(seq),
            "charge": an.charge_at_pH(7),
            "hydrophobic_ratio": hydrophobic_ratio(ca),
            "amphipathicity": calculate_amphipathicity(ca),
            "instability_index": an.instability_index(),
            "cysteines": ca.count("C"),
            "motifs": find_motifs(seq, motifs),
            "domains": find_domains(seq, domains),
            "confidence": float(ensemble[idx]),
            "blast_similarity": float(blast_score),
            "blast_match": blast_match,
            "lgb_score": float(lgb_preds[idx]),
            "dnn_score": float(dnn_preds[idx]),
            "dcnn_score": float(dcnn_preds[idx]),
            "transformer_score": float(transformer_preds[idx])
        })

    for idx in low_idx:
        seq = final_seqs[idx]; cand = final_candidates[idx]; ca = clean_sequence(seq); an = ProteinAnalysis(ca)
        blast_score, blast_match = blast_validation(seq, amp_db)
        low_results.append({
            "peptide": seq,
            "protein_id": cand.get("protein_id", ""),
            "start": cand.get("start", -1),
            "length": len(seq),
            "charge": an.charge_at_pH(7),
            "hydrophobic_ratio": hydrophobic_ratio(ca),
            "amphipathicity": calculate_amphipathicity(ca),
            "instability_index": an.instability_index(),
            "cysteines": ca.count("C"),
            "motifs": find_motifs(seq, motifs),
            "domains": find_domains(seq, domains),
            "confidence": float(ensemble[idx]),
            "blast_similarity": float(blast_score),
            "blast_match": blast_match,
            "lgb_score": float(lgb_preds[idx]),
            "dnn_score": float(dnn_preds[idx]),
            "dcnn_score": float(dcnn_preds[idx]),
            "transformer_score": float(transformer_preds[idx])
        })

    logger.info("Initial high candidates: %d ; low candidates: %d", len(high_results), len(low_results))

    # APPLY ENHANCED FILTERING (this was missing in the first CLI)
    high_results, low_results = apply_enhanced_filtering(high_results, low_results, max_candidates=150)
    logger.info("After enhanced filtering: high=%d low=%d", len(high_results), len(low_results))

    # Save results
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if high_results:
        pd.DataFrame(high_results).to_csv(os.path.join(output_dir, f"high_confidence_amp_candidates_{ts}.csv"), index=False)
    if low_results:
        pd.DataFrame(low_results).to_csv(os.path.join(output_dir, f"low_confidence_amp_candidates_{ts}.csv"), index=False)

    # Logos
    if high_results:
        create_sequence_logo([r["peptide"] for r in high_results], os.path.join(output_dir, f"high_confidence_logo_{ts}.png"))
    if low_results:
        create_sequence_logo([r["peptide"] for r in low_results], os.path.join(output_dir, f"low_confidence_logo_{ts}.png"))

    logger.info("Prediction complete. Results saved to %s", output_dir)


# ----------------------- CLI -----------------------
def main():
    parser = argparse.ArgumentParser(description="InsectAMP: insect antimicrobial peptide prediction using an authorized trained model package")
    parser.add_argument("-i", "--input", required=True, help="Input FASTA file (proteins or peptides).")
    parser.add_argument("-m", "--models", default="auto", help="Folder containing InsectAMP model weights. If omitted, INSECTAMP_MODEL_DIR or packaged local models are used.")
    parser.add_argument("-o", "--output", required=True, help="Output folder for results.")
    parser.add_argument("--no-esm", dest="use_esm", action="store_false", help="Disable ESM embeddings (if not installed).")
    args = parser.parse_args()

    run_prediction(args.input, args.models, args.output, use_esm=args.use_esm)


if __name__ == "__main__":
    main()
