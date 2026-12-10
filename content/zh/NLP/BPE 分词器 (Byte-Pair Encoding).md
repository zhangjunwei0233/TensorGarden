---
title: BPE 分词器 (Byte-Pair Encoding)
draft: "false"
tags:
  - NLP
  - Tokenizer
aliases:
  - BPE
  - Byte-Pair Encoding
lang: zh
translationKey: nlp-bpe
---

## 1. 为什么需要分词：把文字变成数字

神经网络只能处理数字，无法直接读取原始字符串。**分词**（Tokenization）要做的事只有两步：把文本切成一串离散片段（token），再按一张 **词表**（Vocabulary）把每个片段映射成整数编号，交给后续的 [[Transformer架构#词嵌入|词嵌入]] 转为向量。例如：`hugs` $\to$ `[h, ug, s]` $\to$ `[104, 257, 115]`。

## 2. 分词的两难：词表大小与序列长度的权衡

怎么切分文本，面临一对互相拉扯的矛盾：

- **按整词切**：一句话对应的序列最短，但语言里不断出现新词、拼写变体和词形变化，词表根本装不完；遇到词表里没有的词，模型只能当成“未知词”丢掉信息。
- **按字节切**：任何文字都能拆成 256 种基础字节，词表极小且永远不会遇到未知词；代价是同一句话被拉长数倍，而 Transformer 的注意力计算随序列长度平方增长，计算和显存开销会急剧放大。

**换句话说：想让序列短，词表就会膨胀；想让词表小，序列就会变长。** 我们想要的，是在两者之间找到折中。

![[bpe-tradeoff.svg]]

观察 `hug`、`pug`、`bug`——它们都反复包含 `ug`。如果从单字节出发，给高频相邻的 `ug` 分配一个独立编号，就能 **只花一个词表位置，省掉许多重复的切分**；而遇到生僻词时，仍然可以退回更小的片段甚至单字节来表示。

这就是 **BPE**（Byte-Pair Encoding）的核心思路：从最细粒度的字节开始，不断把语料中最常相邻的一对片段合并成新 token，把“哪些片段值得收录进词表”变成了一个简单的计数问题。

> [!eureka] 与 Huffman 编码的共通直觉
> BPE 的思想与经典的 **Huffman 编码** 殊途同归——两者都遵循信息论里“高频短表示、低频长表示”的压缩原则，只不过走了互为对偶的两个方向：
> - **Huffman 编码**：把固定符号映射为 **变长比特串**（高频字符占更少比特）；
> - **BPE**：把 **变长字符片段** 映射为固定宽度的整数编号（高频组合打包成 1 个 token，低频组合拆成多个 token）。

---

## 3. BPE 如何训练：反复合并最高频的相邻片段

现代大语言模型通常从 **256 个 UTF-8 字节** 初始化词表，保证任何语言的文本都能无损表示。在进入合并循环前，还会做两步准备：
- 把 `<|endoftext|>` 这类 **特殊标记** 单独编号并剥离，避免与正文粘连；
- 用正则对正文做 **预分词**，提前在标点和词界处切开（比如把 `bug.` 拆成 `␠bug` 和 `.`），防止合出带标点的冗余词。

准备好后，训练就是一个不断重复的闭环——每转一圈，找出频次最高的相邻 pair，将其合并并写入词表与合并规则表，直到词表达到设定大小：

![[bpe-train-flow.svg]]

```python title="Vanilla 实现"
from collections import Counter

def train_bpe(pretoken_counts: Counter[tuple[bytes, ...]], vocab_size: int, special_tokens: list[str]):
    # 1. 初始化词表：256 个单字节 + 特殊标记
    vocab = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")
    merges: list[tuple[bytes, bytes]] = []

    # 2. 循环：统计相邻对 -> 选最高频 -> 合并并写入词表
    while len(vocab) < vocab_size:
        pair_counts: Counter[tuple[bytes, bytes]] = Counter()
        for seq, freq in pretoken_counts.items():
            for pair in zip(seq, seq[1:]):
                pair_counts[pair] += freq
        if not pair_counts:
            break

        # 频次最高优先；平手时按字典序取大，保证结果确定
        best_pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
        merged = best_pair[0] + best_pair[1]
        vocab[len(vocab)] = merged
        merges.append(best_pair)

        # merge_seq 从左到右扫描序列，将连续出现的 best_pair 替换为 merged
        pretoken_counts = Counter({
            merge_seq(seq, best_pair, merged): freq
            for seq, freq in pretoken_counts.items()
        })

    return vocab, merges
```

---

## 4. BPE 如何使用：按规则顺序编码与查表解码

训练结束后，分词器保存两份静态产物：**词表** `vocab` 和 **按学到先后排好序的合并规则** `merges`。

处理新文本时不再统计频次：先拆成 UTF-8 字节，每一步找出当前序列里在 `merges` 中 **排位最靠前** 的一对进行合并，直到没有可应用的规则，最后查表得到整数编号。之所以必须严格按排位从早到晚合并，是因为后面的长 token 往往建立在前面已合并的短 token 之上（例如 `hug` 依赖先合出的 `ug`）；如果顺序颠倒，先把 `h + u` 合了，依赖 `u + g` 的规则就再也无法触发，同一段文本就会被切成与训练不一致的片段。

解码则按编号取回字节，全部拼接后再统一按 UTF-8 解码——因为一个中文字符或 emoji 可能横跨多个 token，不能逐个 token 单独解码。

![[bpe-encode-decode.svg]]

```python title="Vanilla 实现"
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

## 附录：大规模语料下的工程优化

上面的 Vanilla 实现已经完整呈现了 BPE 的全部原理。当语料扩展到 GB 级别时，瓶颈主要来自训练期“每轮扫描全表”的 $O(V \cdot N)$ 开销，工程实现通常用 **懒删除最大堆 + 倒排索引 + 局部边界更新** 来避免重复计算：

![[bpe-engineering.svg]]

除上图所示的训练核心加速外，工程落地中还有三项常见实践：
- **多进程预分词**：按特殊标记将大文件切分为固定大小的字节块（如 16 MB）并行计数，再汇总去重，避免单进程读入整个语料爆内存；
- **预词级缓存**：高频词在语料中反复出现，以预词字符串为键缓存规则合并后的 token ID 序列（注意只能缓存规则合并结果，不能因为某词恰好在 `vocab` 中就跳过合并顺序）；
- **流式编码与紧凑存储**：大文件通过生成器流式 `yield`，并将结果序列化为 `uint16`（词表 $\le 65{,}535$）或 `uint32` 数组，训练时借助内存映射（`mmap`）零拷贝读取。
