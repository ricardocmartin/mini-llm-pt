import os, argparse, math, time, json
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers import GPT2Config, GPT2LMHeadModel, get_cosine_schedule_with_warmup
try:
    import bitsandbytes as bnb  # noqa
    HAS_BNB = True
except Exception:
    HAS_BNB = False

from src.utils import load_yaml, get_device, seed_everything, ensure_dir, count_parameters
from src.model_config import build_config_from_dict
from src.dataset import StreamWikiDataset

def save_checkpoint(step_dir, model, tokenizer, optim, sched, args_dict):
    os.makedirs(step_dir, exist_ok=True)
    model.save_pretrained(step_dir)
    tokenizer.save_pretrained(step_dir)
    torch.save({"optimizer": optim.state_dict(), "scheduler": sched.state_dict(), "args": args_dict}, os.path.join(step_dir, "trainer_state.pt"))

def evaluate(model, dl, device, max_steps=200):
    model.eval()
    nll, count = 0.0, 0
    with torch.no_grad():
        for i, batch in enumerate(dl):
            if i >= max_steps: break
            x = torch.tensor(batch["input_ids"], dtype=torch.long, device=device)
            y = torch.tensor(batch["labels"], dtype=torch.long, device=device)
            out = model(input_ids=x, labels=y)
            nll += out.loss.item()
            count += 1
    model.train()
    return math.exp(nll / max(1, count))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="ex: configs/config_cuda.yaml ou configs/config_mps.yaml")
    ap.add_argument("--model_cfg", type=str, required=True, help="ex: configs/model_config.yaml")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    mcfg = build_config_from_dict(load_yaml(args.model_cfg))

    seed_everything(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "cpu"))
    print(f"[INFO] device={device}")

    ensure_dir("outputs/checkpoints")
    ensure_dir("outputs/logs")
    ensure_dir("outputs/samples")

    # Tokenizer (SentencePiece) via PreTrainedTokenizerFast
    tok = AutoTokenizer.from_pretrained("tokenizer", use_fast=True, trust_remote_code=True)
    if tok.eos_token is None:
        tok.add_special_tokens({"eos_token": "</s>"})
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Mapear config para GPT2Config
    gpt2conf = GPT2Config(
        vocab_size=mcfg.vocab_size,
        n_layer=mcfg.n_layers,
        n_head=mcfg.n_heads,
        n_embd=mcfg.d_model,
        n_positions=mcfg.max_seq_len,
        n_ctx=mcfg.max_seq_len,
        resid_pdrop=mcfg.dropout,
        embd_pdrop=mcfg.dropout,
        attn_pdrop=mcfg.dropout,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id,
    )
    model = GPT2LMHeadModel(gpt2conf)
    model.resize_token_embeddings(mcfg.vocab_size)

    print(f"[INFO] parâmetros treináveis: {count_parameters(model):,}")

    if device.type == "cuda":
        model = model.to(device)
    elif device.type == "mps":
        model = model.to(device)
    else:
        model = model.to(device)

    # Dataset & DataLoader
    seq_len = int(cfg.get("seq_len", 512))
    train_ds = StreamWikiDataset(tok, seq_len=seq_len, snapshot="20220301.pt", limit=None)
    eval_ds  = StreamWikiDataset(tok, seq_len=seq_len, snapshot="20220301.pt", limit=2000)  # subset

    def collate(batch):
        import torch
        x = [torch.tensor(b["input_ids"], dtype=torch.long) for b in batch]
        y = [torch.tensor(b["labels"], dtype=torch.long) for b in batch]
        x = torch.stack(x, dim=0)
        y = torch.stack(y, dim=0)
        return {"input_ids": x, "labels": y}

    train_dl = DataLoader(train_ds, batch_size=cfg.get("per_device_train_batch_size", 4), collate_fn=collate)
    eval_dl  = DataLoader(eval_ds,  batch_size=cfg.get("eval_batch_size", 8), collate_fn=collate)

    # Otimizador
    if cfg.get("use_bitsandbytes", False) and HAS_BNB and device.type == "cuda":
        optim = bnb.optim.AdamW8bit(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    else:
        optim = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])

    # Scheduler
    warmup = int(cfg.get("warmup_steps", 2000))
    total_steps = int(cfg.get("num_train_steps", 20000))
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=warmup, num_training_steps=total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.get("mixed_precision","fp32")=="fp16" and device.type=="cuda"))

    grad_accum = int(cfg.get("gradient_accumulation_steps", 32))
    log_every  = int(cfg.get("log_every", 100))
    eval_every = int(cfg.get("eval_every", 1000))
    save_every = int(cfg.get("save_every", 1000))

    step = 0
    losses = []
    model.train()

    try:
        for batch in train_dl:
            step += 1
            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)

            with torch.cuda.amp.autocast(enabled=(cfg.get("mixed_precision","fp32")=="fp16" and device.type=="cuda")):
                out = model(input_ids=x, labels=y)
                loss = out.loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step % grad_accum == 0:
                if scaler.is_enabled():
                    scaler.step(optim); scaler.update()
                else:
                    optim.step()
                optim.zero_grad(set_to_none=True)
                sched.step()

            if step % log_every == 0:
                losses.append(out.loss.item())
                print(f"[step {step}] loss={out.loss.item():.4f} lr={sched.get_last_lr()[0]:.2e}")

            if step % eval_every == 0:
                ppl = evaluate(model, eval_dl, device, max_steps=200)
                print(f"[eval @ step {step}] perplexity={ppl:.2f}")

            if step % save_every == 0:
                ckpt_dir = f"outputs/checkpoints/step_{step:06d}"
                save_checkpoint(ckpt_dir, model, tok, optim, sched, {"step": step})
                # Symlink/alias 'latest'
                latest = "outputs/checkpoints/latest"
                if os.path.islink(latest) or os.path.exists(latest):
                    try:
                        if os.path.islink(latest):
                            os.unlink(latest)
                        else:
                            import shutil; shutil.rmtree(latest)
                    except Exception:
                        pass
                os.symlink(os.path.abspath(ckpt_dir), latest, target_is_directory=True)

            if step >= total_steps:
                break

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("[ERRO] CUDA OOM. Diminua per_device_train_batch_size ou seq_len (ex.: 256).")
        raise

    # Salvar final
    ckpt_dir = f"outputs/checkpoints/step_{step:06d}_final"
    save_checkpoint(ckpt_dir, model, tok, optim, sched, {"step": step})
    print(f"[OK] treino finalizado em {ckpt_dir}")

if __name__ == "__main__":
    main()
