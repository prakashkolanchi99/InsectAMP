#!/usr/bin/env bash
set -euo pipefail

# Usage: bash scripts/verify_insectamp_runtime.sh input.fasta /path/to/InsectAMP-model-weights [output_dir]

INPUT_FASTA="${1:-}"
MODEL_DIR="${2:-}"
OUTPUT_DIR="${3:-results_test}"

if [[ -z "$INPUT_FASTA" || -z "$MODEL_DIR" ]]; then
  echo "Usage: bash scripts/verify_insectamp_runtime.sh input.fasta /path/to/InsectAMP-model-weights [output_dir]" >&2
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate insect_amp
export INSECTAMP_MODEL_DIR="$MODEL_DIR"
insectamp -i "$INPUT_FASTA" -o "$OUTPUT_DIR" --no-esm

echo "InsectAMP runtime validation completed. Results written to: $OUTPUT_DIR"
