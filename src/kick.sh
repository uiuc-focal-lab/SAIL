#!/bin/bash

set -e

echo "=== Kick the Tires ==="
echo ""

echo "[1/2] Running small-scale generation pipeline..."
./generation/gen_small.sh
echo "Done. Results saved under src/generation/logs/<timestamp>/results/"
echo ""

echo "[2/2] Running single precision evaluation..."
cd experiments/run_precision && python experiment_precision_mnist_gelu.py && cd ../..
echo "Done. Results saved under src/experiments/run_precision/precision_results/"
echo ""

echo "=== Kick the Tires completed successfully ==="
