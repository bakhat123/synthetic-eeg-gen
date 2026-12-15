#!/bin/bash
cd "$(dirname "$0")/.."
source /opt/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate geneeg
python -u scripts/run_experiment.py --resume "$@"
