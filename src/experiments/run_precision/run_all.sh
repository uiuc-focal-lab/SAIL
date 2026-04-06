#!/bin/bash
set -e
cd "$(dirname "$0")"

python experiment_precision_mnist.py
python experiment_precision_mnist_constraintflow.py
python experiment_precision_mnist_gelu.py
python experiment_precision_mnist_hardtanh.py
python experiment_precision_mnist_relu6.py
python experiment_precision_cifar.py
python experiment_precision_cifar_constraintflow.py
python experiment_precision_cifar_gelu.py
python experiment_precision_cifar_hardtanh.py
python experiment_precision_cifar_relu6.py
