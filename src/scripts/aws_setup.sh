#!/bin/bash
# One-time setup of an AWS EC2 Ubuntu machine for training runs.
# Run it on the machine, from the copied repository root:
#
#   bash src/scripts/aws_setup.sh
#   source ~/venv/bin/activate
#   bash src/scripts/run_background.sh
#
# CPU-only torch: the network is small and most of the time is spent in the simulator.
set -e
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip tmux
python3 -m venv ~/venv
source ~/venv/bin/activate
pip install --upgrade pip
pip install "numpy==2.0.2" "scipy==1.13.1" "matplotlib==3.9.4"
pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
python -c "import numpy, scipy, matplotlib, torch; print('OK, torch', torch.__version__)"
echo "CPU cores: $(nproc)  ->  adjust WORKERS for run_background.sh if needed"
