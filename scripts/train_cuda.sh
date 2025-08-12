#!/usr/bin/env bash
set -e
python src/train.py --config configs/config_cuda.yaml --model_cfg configs/model_config.yaml
