from .bpe import PRETOKEN_RE
import regex as re
import json 

class Tokenizer:
    def __init__(self,vocab,merges,special_tokens=None):
        self.vocab = dict(vocab)
        self.special_tokens = list(special_tokens) if special_tokens else []
        existing = set(self.vocab.values())
        for tok in self.special_tokens:
            b = tok.encode("utf-8")
            if b not in existing:
                self.vocab[len(self.vocab)] = b
                existing.add(b)
        self.vocab_rev = {token: idx for idx, token in self.vocab.items()}
        self.merges=list(merges)
        self.merges_ranks ={(left,right): idx for idx,(left,right) in enumerate(merges)}
        self.special_ids = {t:self.vocab_rev[t.encode("utf-8")] for t in self.special_tokens}

        if self.special_tokens:
            order = sorted(self.special_tokens,key=len,reverse=True)
            alternation = "|".join(re.escape(t) for t in order)
            self.special_re = re.compile("(" + alternation + ")")
        else:
            self.special_re = None

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, encoding='utf-8') as f:
            vocab_json = json.load(f)
        vocab = {int(k): bytes.fromhex(v) for k, v in vocab_json.items()}
        with open(merges_filepath, encoding="utf-8") as f:
            merges_json = json.load(f)
        merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in merges_json]
        return cls(vocab, merges, special_tokens)
        
    def _to_ids(self,pieces):
        return [self.vocab_rev[p] for p in pieces]  

    def _merge(self,pieces):
        while True:
            best_i = None
            best_rank = None
            for i in range(len(pieces)-1):
                a =self.merges_ranks.get((pieces[i],pieces[i+1]))
                if(a is not None):
                    if(best_rank is None or a < best_rank):
                        best_i = i
                        best_rank = a
            if(best_i == None): return pieces
            merged = pieces[best_i] + pieces[best_i + 1]
            pieces = pieces[:best_i] + (merged,) + pieces[best_i + 2:]

    def  encode(self, text):
        if(self.special_re is None): 
            return self._encode_ordinary(text)
        parts = self.special_re.split(text)
        ids = []
        for i, part in enumerate(parts):
            if(i % 2 == 1):
                ids.append(self.special_ids[part])
            else:ids.extend(self._encode_ordinary(part))
        return ids

    def _encode_ordinary(self,text):
        ids = []
        for m in PRETOKEN_RE.finditer(text):
            piece = m.group()
            token_bytes = tuple(bytes([x]) for x in piece.encode("utf-8"))
            t = self._merge(token_bytes)
            ids.extend(self._to_ids(t))  
        return ids
    
    def decode(self,ids):
        data = b"".join(self.vocab[i] for i in ids)
        return data.decode("utf-8",errors="replace")

    def encode_iterable(self, iterable):
        for text in iterable:
            yield from self.encode(text)

if __name__ =='__main__':
    v = {0: b"a", 1: b"b", 2: b"ab"}
    m = [(b"a", b"b")]
    t = Tokenizer(v, m, ["<|endoftext|>"])
    print(t.merges_ranks[(b"a", b"b")])     # 0
    print(t.vocab_rev[b"ab"])              # 2
    print(t.vocab_rev[b"<|endoftext|>"])   # 3
    print(t._merge((b"a", b"b")))
    t = Tokenizer({0: b"h", 1: b"i", 2: b"hi"}, [(b"h", b"i")])
    print(t.encode("hi"))     # [2]
    print(t.encode("hihi"))   # [2, 2]
    print(t.encode(""))       # []
    print(t.decode([2, 2]))   # hihi
    print(t.decode([]))       # 空字符串