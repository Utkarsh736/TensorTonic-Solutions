# QSA Token Selection

Qwen Sparse Attention (QSA) is the full-attention layer Qwen names for Qwen4-Max in its announcement. Qwen4-Max is closed, so the selection rule here comes from Qwen's architecture paper (Qwen Team, On the Design of Qwen3.8-Next Architecture, 2026). Given the indexer's block scores, this problem builds each query's token set and runs attention only over it, which is the step that turns a cheap score into a real saving.

## Fixed windows versus content-selected blocks

The simplest sparse attention is a sliding window, where query $i$ reads the last $w$ tokens and nothing else. It is cheap and keeps local context, but a fact stated a hundred thousand tokens earlier is gone for good, whatever the query asks for. Gemma 3 and GPT-OSS interleave such windows with dense layers so that distant tokens stay reachable.

QSA keeps a fixed budget of $K$ tokens per query, so its cost per query is $O(K)$ like a window, but the indexer chooses which tokens. It selects the $K_B=K/r$ highest-scoring complete blocks $\mathcal B_i$ and expands each block $b$ into its tokens $br$ to $br+r-1$. A block far back in the sequence can win if the indexer scores it highly, so long-range retrieval stays possible at the cost of a short window.

## Why the current block is always kept

The indexer cannot score the block that query $i$ is inside, because that block's pooled key would include positions after $i$. Without a separate rule, the most recent tokens would be invisible, and a query could not even read itself. QSA therefore always adds the tail of the current block,

$$
\left\{r\left\lfloor\tfrac{i+1}{r}\right\rfloor,\dots,i\right\},
$$

which holds between zero and $r-1$ tokens. Writing $i+1$ inside the floor matters at block boundaries. When $i+1$ is a multiple of $r$, query $i$ is the last token of a block that has just become complete, so that block competes in the top-k like any other, and the tail is empty. Using $\lfloor i/r\rfloor$ would add that whole block again as a tail, even when it did not win a place.

Each query therefore reads at most $K+r-1$ tokens. All core heads share one mask, and each head runs scaled dot-product attention restricted to it, with logits divided by $\sqrt{d}$ for head width $d$ and a softmax taken only over $\mathcal S_i$.

## Conventions this exercise fixes

The paper does not give these details, so the exercise fixes them. ReLU makes many block scores exactly zero, and the exercise breaks ties toward the earlier block. The paper truncates expanded blocks to the budget without saying which tokens drop, so every budget here is a multiple of $r$ and no truncation is needed. A query with fewer complete blocks than $K_B$ keeps all of them and never selects a minus-infinity block. The paper says only that the selected set feeds core attention, so the exercise uses standard softmax attention with scale $1/\sqrt{d}$ and one selection shared by every head.

## A boundary with tied zeros

Take $r=2$ and $K=4$, so two blocks are kept. At query 4, blocks 0 and 1 are complete with scores $0.4$ and $0$, and block 2 (tokens 4 and 5) is still filling. Both complete blocks fit in the budget, and the tail is $\{4\}$ because $2\lfloor 5/2\rfloor=4$, so the set is $\{0,1,2,3,4\}$, five tokens.

At query 5, block 2 becomes complete and scores $0$, tying block 1. Block 0 wins first place with $0.4$, and the earlier of the tied blocks, block 1, takes the second place. The tail is empty because $2\lfloor 6/2\rfloor=6>5$, so the set is $\{0,1,2,3\}$ and query 5 does not read itself. The softmax for query 5 then runs over four logits per head, and every other position receives exactly zero weight.

## Common mistakes to avoid

- **Dropping the tail.** Without the current block's tokens, a query that is not on a boundary loses its most recent context, including itself.
- **Computing the tail from $\lfloor i/r\rfloor$.** At block boundaries this re-adds the block that just closed, whether or not it won a place.
- **Breaking ties toward the later block.** Zero scores are common, and the convention keeps the earlier block.
- **Selecting minus-infinity blocks.** A plain top-k on a short row picks incomplete blocks and leaks future tokens.
- **Selecting per head.** The selection comes from the shared indexer and is identical for every core head.
- **Ignoring the mask or the scale.** Full causal attention or unscaled logits give a different output even with the right set.