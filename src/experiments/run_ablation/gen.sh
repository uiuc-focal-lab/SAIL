#!/bin/bash
# Usage: ./gen.sh -m <model> [<model2> ...] -c <domain> [<domain2> ...] --mode <ablation>
# Example: ./gen.sh -m gpt-5 -c deeppoly --mode wo_cex
# Example: ./gen.sh -m gpt-5 -c deeppoly --mode wo_any
#
# --mode options:
#   wo_cex   : no counterexample feedback (gen_wo_cex.py)
#   wo_any   : no counterexample, no repair (gen_wo_any.py)
#
# Supported models:  gpt-4.1 gpt-4o o4-mini gpt-5 gpt-oss
#                    claude deepseek llama llama3.3 llama4
#                    jamba titan nova mistral
# Supported domains: deeppoly ibp deepz

set -e

MODELS=()
DOMAINS=()
MODE="wo_cex"
PARSING="none"

for arg in "$@"; do
    case $arg in
        -m) PARSING="model" ;;
        -c) PARSING="domain" ;;
        --mode) PARSING="mode" ;;
        -*) echo "Unknown option: $arg"; exit 1 ;;
        *)
            if [ "$PARSING" = "model" ]; then
                MODELS+=("$arg")
            elif [ "$PARSING" = "domain" ]; then
                DOMAINS+=("$arg")
            elif [ "$PARSING" = "mode" ]; then
                MODE="$arg"
                PARSING="none"
            fi
            ;;
    esac
done

if [ ${#MODELS[@]} -eq 0 ] || [ ${#DOMAINS[@]} -eq 0 ]; then
    echo "Error: -m <model> and -c <domain> are required"
    echo "Usage: $0 -m <model> [<model2> ...] -c <domain> [<domain2> ...] --mode <wo_cex|wo_any>"
    exit 1
fi

case $MODE in
    wo_cex) SCRIPT="gen_wo_cex.py" ;;
    wo_any) SCRIPT="gen_wo_any.py" ;;
    *) echo "Unknown mode: $MODE. Choose from: wo_cex, wo_any"; exit 1 ;;
esac

cd "$(dirname "$0")"

echo "Starting model server: ${MODELS[*]}"
python ../../generation/models.py -m "${MODELS[@]}" &
MODEL_PID=$!

echo "Waiting for model server to initialize..."
sleep 15

echo "Running ablation (mode=$MODE): models=${MODELS[*]} domains=${DOMAINS[*]}"
python $SCRIPT -m "${MODELS[@]}" -c "${DOMAINS[@]}"

echo "Generation done. Shutting down model server..."
kill $MODEL_PID 2>/dev/null || true
