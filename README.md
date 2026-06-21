# InsectAMP: A Bioinformatics Prediction Suite for Insect Antimicrobial Peptide Discovery

InsectAMP is a reproducible bioinformatics workflow for screening insect protein or peptide FASTA datasets and prioritizing candidate antimicrobial peptides (AMPs). The workflow integrates peptide-level physicochemical descriptors, optional protein-language-model embeddings, and an ensemble of trained deep-learning and machine-learning models to support candidate discovery from insect proteomes, transcriptome-derived open reading frames, venom-associated peptide datasets, immune peptide libraries, and curated FASTA collections.

## Biological scope

Antimicrobial peptides are important components of insect innate immunity and may contribute to host defence, microbial regulation, venom biology, and applied bioprospecting. InsectAMP is designed to assist preliminary computational discovery by ranking peptide/protein sequences according to AMP-like signatures. The output should be interpreted as a prediction-supported prioritization step and should be followed by biological annotation, redundancy checking, domain inspection, expression evidence, and experimental validation where required.

## Computational workflow

The pipeline performs the following major steps:

1. FASTA parsing and sequence quality checking.
2. Peptide/protein descriptor calculation, including length, charge-associated features, hydrophobicity-related features, amino-acid composition, and sequence-derived physicochemical properties.
3. Optional extraction of ESM protein-language-model embeddings.
4. Feature scaling, dimensionality reduction, and anomaly-aware filtering using the trained preprocessing objects.
5. Ensemble prediction using deep neural network, deep convolutional neural network, transformer-based, and gradient-boosting models.
6. Candidate ranking and export of prediction scores, confidence categories, and result files.

## Repository organization

This public release is organized as two GitHub repositories.

```text
InsectAMP/
├── README.md
├── LICENSE
├── environment.yml
├── requirements.txt
├── pyproject.toml
├── MANIFEST.in
├── insectamp/
│   ├── __init__.py
│   ├── cli.py
│   ├── amp_pipeline.py
│   └── models/
│       ├── README.md
│       └── .gitkeep
└── scripts/
    ├── build_insectamp_environment.sh
    └── verify_insectamp_runtime.sh
```

```text
InsectAMP-model-weights/
├── README.md
├── dnn_final.keras
├── dcnn_final.keras
├── transformer_final.keras
├── lgb_final.joblib
├── pca_emb.joblib
├── scaler.joblib
├── iforest.joblib
├── insect_amp_database.fasta
└── model_manifest.sha256
```

The software code and the trained model-weight files are kept in separate repositories to keep the main software repository clean and easier to maintain. For this public release, both repositories may be made publicly available.

## Installation

Install Miniconda, Anaconda, or Mambaforge before starting. Then download the `InsectAMP` repository and open a terminal inside the repository folder.

Create the Conda environment:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate insect_amp
```

Install InsectAMP in editable mode:

```bash
python -m pip install -e .
```

Check whether the command-line interface is available:

```bash
insectamp -h
```

A helper script is also provided:

```bash
bash scripts/build_insectamp_environment.sh
```

## Model-weight setup

Download the companion public repository:

```text
InsectAMP-model-weights
```

After downloading, provide the model folder to InsectAMP in one of two ways.

Option 1: set an environment variable:

```bash
export INSECTAMP_MODEL_DIR=/absolute/path/to/InsectAMP-model-weights
```

Option 2: provide the model path directly during prediction:

```bash
insectamp -i input.fasta -m /absolute/path/to/InsectAMP-model-weights -o results --no-esm
```

The model-weight folder must contain the following files:

```text
dnn_final.keras
dcnn_final.keras
transformer_final.keras
lgb_final.joblib
pca_emb.joblib
scaler.joblib
iforest.joblib
insect_amp_database.fasta
```

## Running prediction

Basic prediction without ESM embeddings:

```bash
insectamp -i input.fasta -o results --no-esm
```

Prediction with an explicit model path:

```bash
insectamp -i input.fasta -m /absolute/path/to/InsectAMP-model-weights -o results --no-esm
```

Prediction with ESM embeddings enabled:

```bash
insectamp -i input.fasta -m /absolute/path/to/InsectAMP-model-weights -o results --use-esm
```

The ESM option requires additional memory and compute resources. For routine screening or systems with limited memory, `--no-esm` is recommended.

## Input format

Input should be a FASTA file containing peptide or protein sequences.

Example:

```text
>candidate_001
MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGE
>candidate_002
GIGKFLHSAKKFGKAFVGEIMNS
```

## Output files

The output directory contains prediction tables and ranked candidate files. Typical outputs include:

```text
results/
├── prediction_summary.csv
├── ranked_amp_candidates.csv
└── candidate_feature_table.csv
```

File names may vary depending on the selected run options and input file name.

## Runtime validation

After installation, a test run can be performed using a FASTA file and the downloaded model-weight folder:

```bash
bash scripts/verify_insectamp_runtime.sh input.fasta /absolute/path/to/InsectAMP-model-weights results_test
```

Successful completion confirms that the Conda environment, package installation, command-line entry point, and model loading are functioning.

## Recommended GitHub web upload

Use two repositories:

```text
InsectAMP
InsectAMP-model-weights
```

For each repository, open GitHub in a browser, create a new repository, select public visibility, choose **Add file → Upload files**, drag and drop the relevant files/folders, and then click **Commit changes**. GitHub supports browser-based file upload through the repository interface, including drag-and-drop upload. Large binary model files may require command-line Git or Git LFS if they exceed GitHub's normal file-size limits.

## Citation

If this software is used in a manuscript, thesis, preprint, or report, cite the GitHub repository and mention the software version, model-weight release, input dataset, and prediction settings used for analysis.

Suggested wording:

```text
Candidate insect antimicrobial peptides were prioritized using InsectAMP, a bioinformatics prediction suite integrating peptide physicochemical descriptors and trained ensemble learning models.
```

## Notes for biological interpretation

InsectAMP predictions should be treated as computational evidence rather than direct functional confirmation. High-scoring sequences should be further assessed using biological context, signal peptide status, domain architecture, redundancy, taxonomic distribution, expression support, and experimental validation where appropriate.
