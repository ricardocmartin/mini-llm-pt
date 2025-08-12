#!/usr/bin/env bash
set -e
python src/generate.py --checkpoint outputs/checkpoints/latest --prompt "A inteligência artificial no Brasil" --max_new_tokens 120 --temperature 0.8 --top_p 0.9
