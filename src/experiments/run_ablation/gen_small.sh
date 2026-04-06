#!/bin/bash
# Small-scale ablation experiment using LLaMA via AWS Bedrock
# Usage: ./gen_small.sh --mode <wo_cex|wo_any>
# Example: ./gen_small.sh --mode wo_cex
# Example: ./gen_small.sh --mode wo_any
#
# --mode options:
#   wo_cex   : no counterexample feedback (gen_wo_cex_small.py)
#   wo_any   : no counterexample, no repair (gen_wo_any_small.py)

set -e

MODE="wo_cex"

for arg in "$@"; do
    case $arg in
        --mode) PARSING="mode" ;;
        *)
            if [ "$PARSING" = "mode" ]; then
                MODE="$arg"
                PARSING="none"
            fi
            ;;
    esac
done

case $MODE in
    wo_cex) SCRIPT="gen_wo_cex_small.py" ;;
    wo_any) SCRIPT="gen_wo_any_small.py" ;;
    *) echo "Unknown mode: $MODE. Choose from: wo_cex, wo_any"; exit 1 ;;
esac

MODELS=("llama4")
DOMAINS=("deeppoly")

cd "$(dirname "$0")"

echo "Starting model server: ${MODELS[*]}"
python ../../generation/models.py -m "${MODELS[@]}" &
MODEL_PID=$!

echo "Waiting for model server to initialize..."
sleep 15

echo "Running small-scale ablation (mode=$MODE): models=${MODELS[*]} domains=${DOMAINS[*]}"
python $SCRIPT -m "${MODELS[@]}" -c "${DOMAINS[@]}"

echo "Generation done. Shutting down model server..."
kill $MODEL_PID 2>/dev/null || true
