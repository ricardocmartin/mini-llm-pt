#!/usr/bin/env bash
set -e
python src/evaluate.py --checkpoint outputs/checkpoints/latest --config configs/config_cuda.yaml --model_cfg configs/model_config.yaml || true
python src/evaluate.py --checkpoint outputs/checkpoints/latest --config configs/config_mps.yaml  --model_cfg configs/model_config.yaml || true
