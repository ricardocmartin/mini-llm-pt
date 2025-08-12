import argparse, glob, os, sentencepiece as spm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_glob", type=str, default="data/raw/*.txt")
    ap.add_argument("--vocab_size", type=int, default=32000)
    ap.add_argument("--output_dir", type=str, default="tokenizer")
    ap.add_argument("--model_type", type=str, default="unigram", choices=["unigram","bpe"])
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    input_files = sorted(glob.glob(args.input_glob))
    if not input_files:
        raise SystemExit(f"Nenhum arquivo encontrado em {args.input_glob}. Rode prepare_data.py primeiro.")

    input_list_path = os.path.join(args.output_dir, "spm_input_files.txt")
    with open(input_list_path, "w", encoding="utf-8") as f:
        for p in input_files:
            f.write(p + "\n")

    model_prefix = os.path.join(args.output_dir, "tokenizer")
    cmd = (
        f"--input={input_list_path} "
        f"--model_prefix={model_prefix} "
        f"--vocab_size={args.vocab_size} "
        f"--model_type={args.model_type} "
        f"--character_coverage=0.9995 "
        f"--input_sentence_size=1000000 "
        f"--shuffle_input_sentence=true "
        f"--unk_id=0 --pad_id=1 --bos_id=2 --eos_id=3"
    )
    spm.SentencePieceTrainer.Train(cmd)
    print(f"[OK] Tokenizer treinado em {args.output_dir}")

if __name__ == "__main__":
    main()
