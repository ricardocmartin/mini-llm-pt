#!/usr/bin/env bash
set -e
python src/prepare_data.py --max_records 200000  --shard_size 2000  # ~exemplo didático
python src/train_tokenizer.py --input_glob "data/raw/*.txt" --vocab_size 32000 --output_dir tokenizer/ --model_type unigram
