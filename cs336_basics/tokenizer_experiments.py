from cs336_basics.tokenizer import Tokenizer
import time
import numpy as np
def ratio(tok, docs):
    total_bytes = 0
    total_tokens = 0
    for d in docs:
        total_bytes += len(d.encode("utf-8"))
        total_tokens += len(tok.encode(d))
    return total_bytes / total_tokens

ts_tok = Tokenizer.from_files("output/bpe/tinystories_vocab.json", "output/bpe/tinystories_merges.json", ["<|endoftext|>"])
owt_tok = Tokenizer.from_files("output/bpe/owt_vocab.json", "output/bpe/owt_merges.json", ["<|endoftext|>"])

text = open("data/owt_valid.txt", encoding="utf-8").read()
docs = text.split("<|endoftext|>")[:10]
ts_text = open("data/TinyStoriesV2-GPT4-valid.txt", encoding="utf-8").read()
ts_docs = [d for d in ts_text.split("<|endoftext|>")[:10] if d.strip()]

owt_docs = [d for d in text.split("<|endoftext|>")[:10] if d.strip()]

print("TinyStories 语料 + TinyStories 词表:", ratio(ts_tok, ts_docs))
print("OWT 语料 + OWT 词表:           ", ratio(owt_tok, owt_docs))
print("OWT 语料 + TinyStories 词表:   ", ratio(ts_tok, owt_docs))
print("TinyStories 语料 + OWT 词表:   ", ratio(owt_tok, ts_docs))

chunk = text[:20_000_000]        # 20MB
t0 = time.perf_counter()
n = sum(1 for _ in owt_tok.encode_iterable([chunk]))
dt = time.perf_counter() - t0

print(f"{n/dt/1e6:.2f} M tokens/s")
print(f"{len(chunk.encode('utf-8'))/dt/1e6:.2f} MB/s")
print(f"825GB 需要 {825e9 / (len(chunk.encode('utf-8'))/dt) / 86400:.1f} 天")

ids = np.fromiter(owt_tok.encode_iterable([text]), dtype=np.uint16)
np.save("output/owt_valid_ids.npy", ids)
print(ids.shape, ids.dtype, ids[:20])