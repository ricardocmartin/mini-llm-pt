# Tokenizer (SentencePiece)

Este diretório armazena os artefatos do tokenizador:
- `tokenizer.model`
- `tokenizer.vocab`

## Como treinar
Exemplo (usa shards criados em `data/raw`):
```bash
python src/train_tokenizer.py \
  --input_glob "data/raw/*.txt" \
  --vocab_size 32000 \
  --output_dir tokenizer/ \
  --model_type unigram
```

Depois, os scripts de treino irão carregar automaticamente o tokenizador a partir de `tokenizer/`.
