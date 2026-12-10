import re
from collections import Counter

PAD, SEP, END = "<pad>", "<sep>", "<end>"
SPECIALS = [PAD, SEP, END]
WORD_RE = re.compile(r" ?\w+| ?[^\w\s]+|\s+")
BASE_CHARS = (
    "abcçdefgğhıijklmnoöprsştuüvyzqwx"
    "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWX"
    "0123456789 \n.,!?;:'\"-()/%+=&*"
)


def merge_pair(symbols, a, b):
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, vocab, merges):
        self.vocab = vocab
        self.merges = merges
        self.stoi = {t: i for i, t in enumerate(vocab)}
        self.cache = {}

    @property
    def pad_id(self):
        return self.stoi[PAD]

    @property
    def sep_id(self):
        return self.stoi[SEP]

    @property
    def end_id(self):
        return self.stoi[END]

    @classmethod
    def train(cls, text, num_merges=0):
        vocab = SPECIALS + sorted(set(text) | set(BASE_CHARS))
        known = set(vocab)
        words = Counter(WORD_RE.findall(text))
        splits = {w: list(w) for w in words}
        merges = []
        for _ in range(num_merges):
            pairs = Counter()
            for w, freq in words.items():
                s = splits[w]
                for pair in zip(s, s[1:]):
                    pairs[pair] += freq
            if not pairs:
                break
            (a, b), freq = pairs.most_common(1)[0]
            if freq < 2:
                break
            merges.append((a, b))
            if a + b not in known:
                vocab.append(a + b)
                known.add(a + b)
            for w in words:
                splits[w] = merge_pair(splits[w], a, b)
        return cls(vocab, merges)

    def split_word(self, word):
        if word not in self.cache:
            symbols = list(word)
            for a, b in self.merges:
                if len(symbols) < 2:
                    break
                symbols = merge_pair(symbols, a, b)
            self.cache[word] = symbols
        return self.cache[word]

    def encode(self, text):
        ids = []
        for word in WORD_RE.findall(text):
            ids.extend(self.stoi[s] for s in self.split_word(word) if s in self.stoi)
        return ids

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids if self.vocab[i] not in SPECIALS)

    def __len__(self):
        return len(self.vocab)

    def add_tokens(self, tokens):
        added = [t for t in tokens if t not in self.stoi]
        for t in added:
            self.stoi[t] = len(self.vocab)
            self.vocab.append(t)
        self.cache = {}
        return added

    def to_dict(self):
        return {"vocab": self.vocab, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_dict(cls, d):
        return cls(d["vocab"], [tuple(m) for m in d["merges"]])
