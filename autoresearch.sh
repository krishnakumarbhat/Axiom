#!/bin/bash
set -euo pipefail

# Autoresearch benchmark runner for Taylor Swimming Sheet RL + SymPy
# Outputs: METRIC name=value lines

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Config
DATA_DIR="${DATA_DIR:-data}"
PHASE="${PHASE:-sft}"
VARIANT="${VARIANT:-0}"
ALGORITHM="${ALGORITHM:-}"
EPOCHS="${EPOCHS:-1}"
EPISODES="${EPISODES:-10}"
BEST_SFT="${BEST_SFT:-}"

# Fast pre-check
python3 -c "import sympy, torch, transformers, peft, bitsandbytes; print('deps ok')" 2>/dev/null || {
    echo "METRIC precheck=0"
    exit 1
}
echo "METRIC precheck=1"

# Generate dataset if not exists
if [ ! -f "${DATA_DIR}/train.jsonl" ]; then
    echo "Generating dataset..."
    python3 -m src.experiment_runner --phase dataset --data-dir "$DATA_DIR" 2>&1
fi

# Run experiment
if [ "$PHASE" = "sft" ]; then
    python3 -m src.experiment_runner \
        --phase sft \
        --variant "$VARIANT" \
        --epochs "$EPOCHS" \
        --data-dir "$DATA_DIR" 2>&1
elif [ "$PHASE" = "rl" ]; then
    python3 -m src.experiment_runner \
        --phase rl \
        --algorithm "$ALGORITHM" \
        --episodes "$EPISODES" \
        --best-sft "$BEST_SFT" \
        --data-dir "$DATA_DIR" 2>&1
elif [ "$PHASE" = "dataset" ]; then
    python3 -m src.experiment_runner --phase dataset --data-dir "$DATA_DIR" 2>&1
fi
