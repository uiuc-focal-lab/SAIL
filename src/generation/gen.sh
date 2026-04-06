#!/bin/bash
# Usage: ./gen.sh -m <model> [<model2> ...] -c <domain> [<domain2> ...]
# Example (single):   ./gen.sh -m gpt-4.1 -c deeppoly
# Example (multiple): ./gen.sh -m gpt-4.1 gpt-4o -c deeppoly ibp
#
# Supported models:  gpt-4.1 gpt-4o o4-mini gpt-5 gpt-oss
#                    claude deepseek llama llama3.3 llama4
#                    jamba titan nova mistral
# Supported domains: deeppoly ibp deepz

set -e

MODELS=()
DOMAINS=()
PARSING="none"

for arg in "$@"; do
    case $arg in
        -m) PARSING="model" ;;
        -c) PARSING="domain" ;;
        -*) echo "Unknown option: $arg"; exit 1 ;;
        *)
            if [ "$PARSING" = "model" ]; then
                MODELS+=("$arg")
            elif [ "$PARSING" = "domain" ]; then
                DOMAINS+=("$arg")
            fi
            ;;
    esac
done

if [ ${#MODELS[@]} -eq 0 ] || [ ${#DOMAINS[@]} -eq 0 ]; then
    echo "Error: -m <model> and -c <domain> are required"
    echo "Usage: $0 -m <model> [<model2> ...] -c <domain> [<domain2> ...]"
    exit 1
fi

cd "$(dirname "$0")"

echo "Starting model server: ${MODELS[*]}"
python models.py -m "${MODELS[@]}" &
MODEL_PID=$!

echo "Waiting for model server to initialize..."
sleep 15

echo "Running generation: models=${MODELS[*]} domains=${DOMAINS[*]}"
python gen.py -m "${MODELS[@]}" -c "${DOMAINS[@]}"

echo "Generation done. Shutting down model server..."
kill $MODEL_PID 2>/dev/null || true
