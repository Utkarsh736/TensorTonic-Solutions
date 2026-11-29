# QSA Block Indexer

Qwen Sparse Attention (QSA) is the full-attention layer that Qwen names for Qwen4-Max in its announcement, placed after every three Gated DeltaNet layers. Qwen4-Max itself is closed, and its sizes are not published, so the equations here come from Qwen's architecture paper (Qwen Team, On the Design of Qwen3.8-Next Architecture, 2026). This problem builds the first half of QSA, the indexer that gives every query a score for every compressed block of keys.

## Why dense attention needs an index

A dense causal attention layer compares query $i$ with all $i+1$ earlier keys, so a sequence of $T$ tokens costs on the order of $T^2$ dot products of full head width. Qwen4-Max serves a context of one million tokens, and at that length the quadratic term dominates both compute and memory traffic. Sparse attention keeps only a fixed budget of keys per query, but something has to decide which keys, and that decision must cost much less than the attention it replaces.

QSA makes the decision at block granularity. It splits the keys into non-overlapping blocks of $r$ tokens and scores each block once, so the indexer compares query $i$ with about $i/r$ block keys instead of $i$ token keys. The indexer is also narrow, a multi-query attention with a few query heads and a single shared key head, so each comparison is cheap.

## Token-level keys versus block-level keys

A token-level indexer would keep one key per token and score all of them, which saves width but leaves the number of comparisons at $T^2$. QSA instead averages the projected keys of each block into one vector and normalizes it,

$$
\hat k_b=\operatorname{RMSNorm}\left(\frac{1}{r}\sum_{t=p_b}^{p_b+r-1}W_Kx_t;\gamma_k\right),
$$

where $p_b=br$ is the first position of block $b$, $x_t$ is the hidden state of token $t$, $W_K$ is the shared key projection, and $\gamma_k$ is the key norm weight. The block key summarizes its tokens, so a block whose tokens matter to the query should score high as a whole, and the selected block is later expanded back into its $r$ tokens.

The order of operations matters. Averaging happens before rotary position encoding, because rotating each token at its own position and then averaging would mix $r$ different rotations into one vector that matches no single position. After pooling, the block key is rotated once at its start position $p_b$, while each query $\hat q_i^h$ is rotated at its own position $i$. The norm also comes after pooling, so the block key has unit root mean square regardless of how much its tokens cancel.

## Scoring and the block-causal frontier

Each head contributes a clipped dot product, and the heads are added,

$$
I_{ib}=\sum_{h=1}^{H}\operatorname{ReLU}\left(\langle q_i^h,\bar k_b\rangle\right),
$$

where $q_i^h$ is the rotated query of head $h$ and $\bar k_b$ is the rotated block key. ReLU makes a head that dislikes a block contribute zero instead of a negative vote, so many scores are exactly zero. A block is scored only once its last token $p_b+r-1$ is at or before the query. A block that is still being filled would expose keys from positions after $i$ through the average, so it receives minus infinity, and a trailing group shorter than $r$ never forms a block at all. The next problem keeps the tokens of that unfinished block through a separate rule.

## Conventions this exercise fixes

The paper adopts zero-centered RMSNorm without printing it, so this exercise uses the Qwen3-Next form $v/\sqrt{\operatorname{mean}(v^2)+10^{-6}}\odot(1+\gamma)$, whose weight starts at zero. The paper rotates only part of each indexer head without saying which features, so the exercise follows Qwen3-Next and rotates the leading rotary features in the rotate-half layout with frequencies $\theta^{-2j/d_{\text{rot}}}$. Both operations are supplied as helpers.

## A two-token block with two heads

Take $r=2$, two feature dimensions, all of them rotated, a base of 10000, and zero norm weights. Tokens 0 and 1 project to keys $(1,0)$ and $(0,1)$. Their average $(0.5,0.5)$ has mean square $0.25$, so the norm gives about $(1,1)$, and rotation at position 0 leaves it unchanged.

At query 1 the block is complete because its last token is 1. Suppose head 1 projects to $(2,-2)$, which normalizes to about $(1,-1)$ and rotates by one radian to $(1.3818,0.3012)$, giving a dot product of $1.6829$. Head 2 projects to $(-1,-2)$ and ends at $(0.7227,-1.2156)$ with a dot product of $-0.4930$, which ReLU clips to zero. The score is $I_{1,0}=1.6829$, while clipping after the sum would give $1.1900$.

Rotating the block key at its end position 1 instead of its start would give $(-0.3012,1.3818)$, which is orthogonal to head 1's query, and the score would collapse to zero. Rotating the two keys before averaging gives a third answer, $0.9588$.

## Common mistakes to avoid

- **Rotating keys before pooling.** The average of differently rotated keys does not correspond to any position.
- **Rotating the block key at its last position or at zero.** The paper places each pooled key at its block's start position $p_b=br$.
- **Normalizing token keys before averaging.** The norm acts on the pooled vector, after pooling.
- **Clipping after the head sum.** ReLU applies to each head's dot product, so negative heads cannot cancel positive ones.
- **Using a token-causal mask.** Letting a query see the block it is inside leaks future keys through the average.
- **Counting a trailing partial group as a block.** Only $\lfloor T/r\rfloor$ complete blocks exist.