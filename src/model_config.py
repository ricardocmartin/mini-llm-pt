from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 32000
    n_layers: int = 8
    n_heads: int = 8
    d_model: int = 512
    d_ff: int = 2048
    max_seq_len: int = 512
    dropout: float = 0.1
    tie_word_embeddings: bool = True
    rope: bool = True

def build_config_from_dict(d: dict) -> ModelConfig:
    return ModelConfig(**d)

def pretty_print(cfg: ModelConfig):
    for k, v in cfg.__dict__.items():
        print(f"{k}: {v}")
