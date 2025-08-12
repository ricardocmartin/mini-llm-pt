import os, argparse, datetime
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--prompt", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained("tokenizer", use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = GPT2LMHeadModel.from_pretrained(args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model.to(device)
    model.eval()

    inputs = tok(args.prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id
        )

    text = tok.decode(out[0], skip_special_tokens=True)
    os.makedirs("outputs/samples", exist_ok=True)
    fname = datetime.datetime.now().strftime("outputs/samples/sample_%Y%m%d_%H%M.txt")
    with open(fname, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"[OK] Amostra salva em {fname}")

if __name__ == "__main__":
    main()
