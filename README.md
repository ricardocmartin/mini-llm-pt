# 🧠 Mini-LLM PT-BR — Projeto Didático

Criação e treino **do zero** de um mini Transformer *decoder-only* (~35M params) em PT-BR com dados da Wikipédia, para fins **educacionais**. O mesmo projeto roda em **CUDA (GTX 1660 Super)** e **MPS (Mac M1)** para comparação.

## Arquitetura
- Transformer *decoder-only* (causal LM)
- `n_layers=8`, `n_heads=8`, `d_model=512`, `d_ff=2048`
- `max_seq_len=512`, `dropout=0.1`, vocabulário 32k (SentencePiece)
- Treino: *next-token prediction* (cross-entropy)

## Requisitos
- Python 3.10+
- CUDA (PC) **ou** MPS (Mac).
- Instale as libs: `pip install -r requirements.txt` (no Mac, ignore `bitsandbytes`).

## Passo a passo
```bash
# 1) Preparar ambiente
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt

# 2) Preparar dados + treinar tokenizador (SentencePiece)
bash scripts/prepare_data.sh

# 3) Treinar modelo
# CUDA (PC 1660 Super)
bash scripts/train_cuda.sh
# MPS (Mac M1)
bash scripts/train_mps.sh

# 4) Avaliar perplexidade
bash scripts/evaluate.sh

# 5) Gerar amostras
bash scripts/generate_samples.sh
```

## Medições sugeridas
Preencha esta tabela após alguns milhares de steps.

| Máquina     | Tempo/100 steps | VRAM/RAM | Batch efetivo | Seq_len | PPL eval |
|-------------|------------------|----------|---------------|---------|----------|
| PC (1660)   |                  |          |               |         |          |
| Mac M1      |                  |          |               |         |          |

## Troubleshooting
- **OOM**: reduza `seq_len` para 256 ou diminua `per_device_train_batch_size`/aumente `gradient_accumulation_steps`.
- **MPS fp16 instável**: mude `mixed_precision` para `fp32` in `configs/config_mps.yaml`.
- **bitsandbytes no Mac**: não é suportado; use AdamW padrão ou Adafactor.

Boa exploração! :)
