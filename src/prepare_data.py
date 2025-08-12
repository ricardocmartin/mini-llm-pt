import argparse, os
from datasets import load_dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=str, default="20220301.pt")
    ap.add_argument("--max_records", type=int, default=200000)
    ap.add_argument("--shard_size", type=int, default=2000)
    args = ap.parse_args()

    os.makedirs("data/raw", exist_ok=True)
    ds = load_dataset("wikipedia", args.snapshot, split="train", streaming=True)
    shard_idx, written, f = 0, 0, None

    def open_new():
        nonlocal f, shard_idx, written
        if f: f.close()
        path = f"data/raw/wiki_pt_{shard_idx:03d}.txt"
        f = open(path, "w", encoding="utf-8")
        shard_idx += 1
        written = 0
        return f

    f = open_new()
    total = 0
    for ex in ds:
        text = ex.get("text", "").strip()
        if len(text) < 128:
            continue
        f.write(text.replace("\n\n", "\n").strip() + "\n\n")
        written += 1
        total += 1
        if written >= args.shard_size:
            f = open_new()
        if args.max_records and total >= args.max_records:
            break
    f.close()
    print(f"[OK] Escritos {total} registros em {shard_idx} shards em data/raw/")

if __name__ == "__main__":
    main()
