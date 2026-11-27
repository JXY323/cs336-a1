import regex as re
from collections import Counter 
from collections import defaultdict
import json
from pathlib import Path
path = "data/owt_train.txt"
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
special_tokens = ["<|endoftext|>"]

PRETOKEN_RE = re.compile(PAT)

def pretokenize(text:str,special_tokens:list[str])->Counter[tuple[int,...]]:
    if special_tokens:
        special_pattern = "|".join(re.escape(token) for token in special_tokens)
        parts = re.compile(special_pattern).split(text)
    else:
        parts = [text]
    pre_token_counts = Counter()
    for part in parts:
        for match in PRETOKEN_RE.finditer(part):
            piece = match.group()
            token_bytes = tuple(piece.encode("utf-8"))
            pre_token_counts[token_bytes]+=1
    return pre_token_counts

def count(pre_token_counts:Counter[tuple[int,...]])->Counter[tuple[int,int]]:
    pair_counts = Counter()
    for token_sequence,frequency in pre_token_counts.items():
        for i in range(len(token_sequence)-1):
            pair_counts[(token_sequence[i],token_sequence[i+1])]+=frequency
    return pair_counts

def  best_pair(pair_counts:Counter[tuple[int,int]])->tuple[int,int]:
    if not pair_counts:return None
    pair = max(
        pair_counts,
        key=lambda pair:(pair_counts[pair],pair),
    )
    return pair

def u_b(pre_token_counts:Counter[tuple[int,...]])->Counter[tuple[bytes,...]]:
    b = Counter()
    for token_sequence,frequency in pre_token_counts.items():
        new_sequence = tuple(bytes([value]) for value in token_sequence)
        b[new_sequence]+=frequency
    return b

def countbyte(b:Counter[tuple[bytes,...]])->Counter[tuple[bytes,bytes]]:
    pair_counts = Counter()
    for token_sequence,frequency in b.items():
        for i in range(len(token_sequence)-1):
            pair_counts[(token_sequence[i],token_sequence[i+1])]+=frequency
    return pair_counts

def seq_pair(sequence:tuple[bytes,...])-> Counter[bytes,bytes]:
    total = Counter()
    for left,right in zip(sequence,sequence[1:]):
        total[(left,right)]+=1
    return total

def pair_merge(sequence:tuple[bytes,...],best_pair:tuple[bytes,bytes])-> tuple[bytes, ...]:
    new_tokens=[]
    i=0
    while(i<len(sequence)):
        if(i+1<len(sequence) and sequence[i]==best_pair[0] and sequence[i+1]==best_pair[1]):
            new_tokens.append(best_pair[0]+best_pair[1])
            i+=2
        else:
            new_tokens.append(sequence[i])
            i+=1
    return tuple(new_tokens)

def remove_id(w, pair_to_words, local, lists, pair_bytes_counts):
    freq = lists[w][1]
    for pair, n in local[w].items():
        pair_bytes_counts[pair] -= n * freq
        if pair_bytes_counts[pair] == 0:
            del pair_bytes_counts[pair]

        ids = pair_to_words.get(pair)
        if ids is not None:
            ids.discard(w)
            if not ids:
                del pair_to_words[pair]

def add_id(w, new_seq, pair_to_words, local, lists, pair_bytes_counts):
    freq = lists[w][1]
    new_local = seq_pair(new_seq)          # ← 数据源换成新序列
    for pair, n in new_local.items():      # ← 遍历新表
        pair_bytes_counts[pair] += n * freq
        pair_to_words[pair].add(w)         # ← defaultdict 自动建键，不要 .get
    local[w] = new_local                   # ← 状态替换
    lists[w] = (new_seq, freq)

def apply_merge(best_pair, pair_to_words, local, lists, pair_bytes_counts)->(Counter[tuple[bytes,...]],Counter[tuple[bytes,bytes]]):
    pair_id = list(pair_to_words.get(best_pair, ()))
    for i in pair_id:
        new_seq = pair_merge(lists[i][0],best_pair)
        remove_id(i,pair_to_words, local, lists, pair_bytes_counts)
        add_id(i, new_seq, pair_to_words, local, lists, pair_bytes_counts)

def merge_once(bytetokenize:Counter[tuple[bytes,...]],best_pair:tuple[bytes,bytes])->(Counter[tuple[bytes,...]],Counter[tuple[bytes,bytes]]):
    new_bytes_seq = Counter()
    pair_counts = Counter()
    for sequence,frequency in bytetokenize.items():
        i=0
        new_tokens=[]
        while(i<len(sequence)):
            if(i+1<len(sequence)):
                
                if(sequence[i]==best_pair[0] and sequence[i+1]==best_pair[1]):
                    new_tokens.append(best_pair[0]+best_pair[1])
                    i+=2
                else:
                    new_tokens.append(sequence[i])
                    i+=1
            else:
                new_tokens.append(sequence[i])
                i+=1
            if len(new_tokens)>1:
                pair_counts[(new_tokens[len(new_tokens)-2],new_tokens[len(new_tokens)-1])]+=frequency
        new_sequence=tuple(new_tokens)
        new_bytes_seq[new_sequence]+=frequency
    return new_bytes_seq,pair_counts



def train_bpe(input_path:str, vocab_size:int, special_tokens: list[str],)->tuple[dict[int, bytes],list[tuple[bytes,bytes]]]:
    with open(input_path, encoding='utf-8') as f:
        text = f.read()
    a = pretokenize(text,special_tokens)
    bytetokenize = u_b(a)

    lists = []
    id_c = Counter()
    local = {}
    pair_to_words = defaultdict(set)
    for i,(seq,freq) in enumerate(bytetokenize.items()):
        lists.append((seq,freq))
        id_c[i]+=freq
        local[i] = Counter()
        for left,right in zip(seq,seq[1:]):
            local[i][(left, right)] += 1
            pair_to_words[(left, right)].add(i)
            
    total = Counter()
    for i,c in local.items():
        f = lists[i][1]
        for p,n in c.items():
            total[p] += n*f
    
    pair_bytes_counts=countbyte(bytetokenize)
    assert total == pair_bytes_counts

    vocab = {i: bytes([i]) for i in range(256)}
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")
    merges = [] 
    while(len(vocab)<vocab_size):
        byte_best_pair = best_pair(pair_bytes_counts)
        if(byte_best_pair is None):break
        merges.append((byte_best_pair[0],byte_best_pair[1]))
        vocab[len(vocab)] = (byte_best_pair[0]+byte_best_pair[1])
        apply_merge(byte_best_pair, pair_to_words, local, lists, pair_bytes_counts)
        assert byte_best_pair not in pair_bytes_counts      
    return (vocab,merges)
'''def main():
    a = pretokenize(text,["<|endoftext|>"])
    pair_counts = count(a)
    number_best_pair = best_pair(pair_counts)
    bytetokenize = u_b(a)
    pair_bytes_counts=countbyte(bytetokenize)
    byte_best_pair = best_pair(pair_bytes_counts)
    once = merge_once(bytetokenize,byte_best_pair)
'''
def main():
    vocab,merges = train_bpe(path,32000,special_tokens)
    print(len(vocab))
    print(len(merges))

    vocab_for_json = {}
    for token_id,token_bytes in vocab.items():
        vocab_for_json[token_id] = token_bytes.hex()
    output_dir = Path("output/bpe")
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = output_dir / "owt_vocab.json"
    with vocab_path.open("w", encoding="utf-8") as vocab_file:
        json.dump(vocab_for_json, vocab_file, indent=2)
    print(f"词表已保存到 {vocab_path}")

    merges_for_json = []
    for left, right in merges:
        merges_for_json.append([left.hex(), right.hex()])

    merges_path = output_dir / "owt_merges.json"
    with merges_path.open("w", encoding="utf-8") as merges_file:
        json.dump(merges_for_json, merges_file, indent=2)

    print(f"合并规则已保存到 {merges_path}")

if __name__ == "__main__":
    main()