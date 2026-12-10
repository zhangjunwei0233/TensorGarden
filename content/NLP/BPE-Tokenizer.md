---
title: BPE Tokenizer (Byte-Pair Encoding)
draft: "false"
tags:
  - NLP
  - Tokenizer
aliases:
  - BPE
  - Byte-Pair Encoding
lang: en
translationKey: nlp-bpe
---

## 1. Converting Raw Text into Discrete Integer Tokens

Neural networks operate on numbers and cannot ingest raw strings directly. **Tokenization** bridges that gap in two steps: segment text into discrete chunks (tokens), then map each token via a **vocabulary** table to an integer ID that downstream embedding layers convert into vectors. For example: `hugs` $\to$ `[h, ug, s]` $\to$ `[104, 257, 115]`.

## 2. Balancing Vocabulary Size Against Sequence Length with Subwords

Choosing how finely to slice text faces an inherent tug-of-war:

- **Whole-word splitting** produces the shortest token sequences, yet language constantly invents new words, misspellings, and inflections. No fixed vocabulary can hold them all, forcing unseen words into information-destroying "unknown" placeholders.
- **Byte-level splitting** represents any text on Earth using just 256 base bytes, guaranteeing zero unknown tokens. The price is sequences several times longer—painful for Transformers whose self-attention scales quadratically with sequence length.

**Shrinking sequences inflates the vocabulary; shrinking the vocabulary stretches sequences.** We want the middle ground.

![[bpe-tradeoff-en.svg]]

Notice how `hug`, `pug`, and `bug` all share `ug`. Starting from individual bytes and dedicating a single vocabulary slot to the frequent pair `ug` saves repeated splits across the corpus, while rare words can still fall back cleanly to smaller pieces or single bytes.

This is the core idea of **Byte-Pair Encoding (BPE)**: begin at the finest granularity (bytes) and iteratively merge whichever adjacent pair occurs most often in the corpus—turning "which pieces deserve a vocabulary entry?" into a simple counting problem.

> [!eureka] Dual Intuition with Huffman Coding
> BPE shares the same information-theoretic compression instinct as classical **Huffman coding**—"short representations for frequent patterns, longer ones for rare patterns"—approached from the dual direction:
> - **Huffman coding** maps fixed symbols to **variable-length bit strings** (frequent symbols take fewer bits);
> - **BPE** maps **variable-length byte chunks** to fixed-width integer IDs (frequent combinations collapse into 1 token, rare ones stay split into several).

---

## 3. Training BPE by Iteratively Merging the Most Frequent Pair

Modern language models initialize the vocabulary with all **256 UTF-8 bytes**, ensuring lossless coverage of every language and symbol. Two lightweight steps run before the merge loop begins:
- Assign dedicated IDs to **special tokens** like `<|endoftext|>` and isolate them so they never merge across document boundaries;
- **Pre-tokenize** regular text with a regex along word and punctuation boundaries (splitting `bug.` into `␠bug` and `.`) so redundant punctuation-attached variants are never merged together.

Training then runs a single closed loop: count adjacent pairs, merge the most frequent pair, append it to both the vocabulary and the ordered merge list, and repeat until reaching the target vocabulary size.

![[bpe-train-flow-en.svg]]

```python title="Vanilla Implementation"
from collections import Counter

def train_bpe(pretoken_counts: Counter[tuple[bytes, ...]], vocab_size: int, special_tokens: list[str]):
    # 1. Initialize vocabulary: 256 single bytes + special tokens
    vocab = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")
    merges: list[tuple[bytes, bytes]] = []

    # 2. Loop: count adjacent pairs -> pick top pair -> merge & record
    while len(vocab) < vocab_size:
        pair_counts: Counter[tuple[bytes, bytes]] = Counter()
        for seq, freq in pretoken_counts.items():
            for pair in zip(seq, seq[1:]):
                pair_counts[pair] += freq
        if not pair_counts:
            break

        # Highest frequency wins; break ties lexicographically for determinism
        best_pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
        merged = best_pair[0] + best_pair[1]
        vocab[len(vocab)] = merged
        merges.append(best_pair)

        # merge_seq scans left-to-right replacing adjacent best_pair with merged
        pretoken_counts = Counter({
            merge_seq(seq, best_pair, merged): freq
            for seq, freq in pretoken_counts.items()
        })

    return vocab, merges
```

---

## 4. Encoding in Strict Merge Rank Order and Decoding via Byte Concatenation

After training, the tokenizer stores two static artifacts: the **vocabulary** `vocab` and the **ordered merge rules** `merges`.

Encoding new text never recounts corpus frequencies: split each pre-token into UTF-8 bytes, repeatedly apply whichever present pair has the **earliest rank** in `merges` until no applicable rule remains, then look up the resulting token IDs. Following merge rank order strictly is essential because later long tokens depend on earlier shorter merges (for example, `hug` relies on `ug` having been formed first); merging `h + u` prematurely would block the `u + g` rule and fragment the word differently from training.

Decoding reverses the lookup to retrieve byte chunks, concatenates them all first, and decodes the combined byte stream as UTF-8—because multi-byte characters like Chinese glyphs or emoji can span multiple tokens and cannot be decoded token by token.

![[bpe-encode-decode-en.svg]]

```python title="Vanilla Implementation"
def encode_pretoken(text_bytes: bytes, merges_rank: dict[tuple[bytes, bytes], int], vocab_to_id: dict[bytes, int]) -> list[int]:
    tokens = [bytes([b]) for b in text_bytes]
    while len(tokens) > 1:
        best_pair = min(
            zip(tokens, tokens[1:]),
            key=lambda p: merges_rank.get(p, float("inf")),
        )
        if best_pair not in merges_rank:
            break
        tokens = merge_seq(tokens, best_pair, best_pair[0] + best_pair[1])
    return [vocab_to_id[t] for t in tokens]

def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
```

---

## Appendix: Engineering Optimizations for Large-Scale Corpora

The vanilla implementation captures the full algorithm. On gigabyte-scale corpora, the bottleneck is rescanning every pre-token on every merge ($O(V \cdot N)$). Production trainers eliminate full scans using a **lazy-deletion max-heap + inverted pair index + local boundary delta updates**:

![[bpe-engineering-en.svg]]

Alongside the core training loop speedup, three practical engineering techniques round out real-world tokenizers:
- **Multiprocess pre-tokenization**: Chunk large files along special-token boundaries (e.g., 16 MB blocks) to count unique pre-tokens in parallel without blowing up RAM;
- **Pre-token encoding cache**: Cache merged ID sequences keyed by pre-token string (always caching the merge-ordered output, never bypassing merge order simply because a string happens to exist in `vocab`);
- **Streaming & compact storage**: Yield token IDs lazily via generators and serialize datasets as `uint16` (for vocabularies $\le 65{,}535$) or `uint32` arrays readable via zero-copy `mmap` during training.
