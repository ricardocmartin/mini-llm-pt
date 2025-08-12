from datasets import load_dataset
import re
from torch.utils.data import IterableDataset
from transformers import PreTrainedTokenizerFast

def clean_text(t: str) -> str:
    t = t.replace("\xa0", " ").strip()
    t = re.sub(r"\s+", " ", t)
    return t

def load_wikipedia_pt(snapshot: str = "20220301.pt", split="train", streaming=True):
    return load_dataset("wikipedia", snapshot, split=split, streaming=streaming)

class StreamWikiDataset(IterableDataset):
    def __init__(self, tokenizer: PreTrainedTokenizerFast, seq_len: int, snapshot: str = "20220301.pt", limit: int = None):
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self.snapshot = snapshot
        self.limit = limit

    def __iter__(self):
        ds = load_wikipedia_pt(self.snapshot, split="train", streaming=True)
        buffer_ids = []
        count = 0
        for ex in ds:
            text = clean_text(ex.get("text", ""))
            if len(text) < 128:
                continue
            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            buffer_ids.extend(ids + [self.tokenizer.eos_token_id])
            while len(buffer_ids) >= self.seq_len + 1:
                x = buffer_ids[:self.seq_len]
                y = buffer_ids[1:self.seq_len+1]
                buffer_ids = buffer_ids[self.seq_len:]
                yield {"input_ids": x, "labels": y}
                count += 1
                if self.limit and count >= self.limit:
                    return
