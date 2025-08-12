import os, argparse, math
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, GPT2LMHeadModel
from src.utils import load_yaml, get_device
from src.dataset import StreamWikiDataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--model_cfg", type=str, required=True)
    ap.add_argument("--max_eval_steps", type=int, default=500)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    device = get_device(cfg.get("device","cpu"))

    tok = AutoTokenizer.from_pretrained("tokenizer", use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = GPT2LMHeadModel.from_pretrained(args.checkpoint)
    model.to(device)
    model.eval()

    seq_len = int(cfg.get("seq_len", 512))
    ds = StreamWikiDataset(tok, seq_len=seq_len, snapshot="20220301.pt", limit=None)

    def collate(batch):
        import torch
        x = [torch.tensor(b["input_ids"], dtype=torch.long) for b in batch]
        y = [torch.tensor(b["labels"], dtype=torch.long) for b in batch]
        x = torch.stack(x, dim=0)
        y = torch.stack(y, dim=0)
        return {"input_ids": x, "labels": y}

    dl = DataLoader(ds, batch_size=cfg.get("eval_batch_size", 8), collate_fn=collate)

    nll, count = 0.0, 0
    with torch.no_grad():
        for i, batch in enumerate(dl):
            if i >= args.max_eval_steps: break
            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)
            out = model(input_ids=x, labels=y)
            nll += out.loss.item()
            count += 1

    ppl = math.exp(nll / max(1, count))
    print(f"[EVAL] perplexity={ppl:.2f} (steps={count})")

if __name__ == "__main__":
    main()
