#!/usr/bin/env bash
set -euo pipefail

# Build the InsectAMP Conda environment and install the software package.
# Run this script from inside the InsectAMP repository.

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda was not found. Install Miniconda, Anaconda, or Mambaforge first." >&2
  exit 1
fi

conda env update -n insect_amp -f environment.yml --prune || conda env create -f environment.yml
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate insect_amp
python -m pip install -e .
python -m compileall -q insectamp
insectamp -h

echo "InsectAMP environment is ready. Activate it with: conda activate insect_amp"
