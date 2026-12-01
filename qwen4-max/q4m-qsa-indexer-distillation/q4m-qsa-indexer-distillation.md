# QSA Indexer Distillation

Qwen Sparse Attention lets each query attend to a few key blocks chosen by a small indexer. The indexer only helps if its scores rank blocks the way dense attention would, so Qwen teaches it that ranking by distilling the dense attention of the same model. This problem is about the two KL losses that do the teaching, one over every complete block and one over the blocks QSA actually keeps.

## Where the indexer sits in Qwen4-Max

Qwen4-Max is a closed model. Qwen's announcement names Gated DeltaNet with Qwen Sparse Attention in a three to one layout as part of its design, and the equations used here come from Qwen's architecture paper (Qwen Team, 2026, Section 2.1.2). In a QSA layer the indexer pools keys into blocks of size $r$ and scores every complete block for each query. The top $K_B$ blocks, plus the tokens of the query's own unfinished block, form the token set that core attention reads.

## Why the indexer is distilled from dense attention

Selection is a top-k, which passes no gradient back to the scores, so the language-model loss gives an indexer trained from scratch no signal about which blocks it should have chosen. A randomly initialized indexer would also pick useless blocks, and the backbone would then train against a broken attention pattern.

Dense attention already shows where each query looks. Distillation turns it into a target with one probability per block, so the indexer gets a direct signal even for blocks it would never have picked.

## From token attention to a block target

The teacher has $H$ heads, and the indexer has a single score per block and query. Summing the heads and normalizing each row gives one token distribution $a_{i,:}$ per query. Within each block the target keeps the largest token weight, which the paper motivates as preserving salient token-level signals that averaging would dilute. A block that holds one strongly attended token and three ignored ones should still rank high, while a mean would cut its value by a factor of four. Normalizing the pooled values to sum to one gives the target $\hat a_{i,:}$.

The indexer scores an unfinished block as minus infinity, yet teacher attention still reaches keys in the query's current block. The paper states that only complete key blocks enter the loss, and this exercise fixes the remaining details. The target is max-pooled over complete blocks only and then L1-normalized, so teacher mass on the current block and on trailing keys is dropped. Queries with no complete block are excluded, and the mean runs over the remaining $N$ queries. A term with zero teacher probability contributes zero, following the usual convention $0\log 0=0$.

## What each stage teaches

Stage 1 matches $\hat a_{i,:}$ against the indexer softmax over every complete block with $D_{\mathrm{KL}}(\hat a_{i,:}\,\Vert\,\operatorname{softmax}(I_{i,:}))$, where $I_{i,:}$ holds the indexer scores of query $i$. Its purpose is a warm start, and the paper trains only the indexer for 1,000 steps in this stage before QSA is switched on and the backbone trains under the sparse pattern.

Stage 2 restricts both distributions to the selected set $\mathcal B_i$ and renormalizes them there. Once selection is active, only the blocks in $\mathcal B_i$ reach core attention, so the loss asks the indexer to reproduce the teacher's relative weights among the blocks it keeps. Renormalizing makes both sides proper distributions over $\mathcal B_i$. With a single selected block both sides equal one, and the stage 2 term vanishes.

## A three-block example

Take $T=7$, $r=2$ and query $i=6$ with two heads. The head rows are $(0.10, 0.30, 0.20, 0.10, 0.15, 0.05, 0.10)$ and $(0.30, 0.10, 0.05, 0.05, 0.25, 0.05, 0.20)$. Their sum divided by its total of 2 is

$$
a_{6,:}=(0.200,\ 0.200,\ 0.125,\ 0.075,\ 0.200,\ 0.050,\ 0.150)
$$

Blocks 0, 1 and 2 cover keys 0 to 5 and are complete. Key 6 belongs to the unfinished block, so its weight of 0.150 is dropped. Max pooling gives $(0.200, 0.125, 0.200)$ with sum $0.525$, and the target is $\hat a_{6,:}=(0.381, 0.238, 0.381)$.

With scores $(1, 0, 2)$ the indexer softmax is $(0.245, 0.090, 0.665)$. The three KL terms are $0.169$, $0.232$ and $-0.212$, so the stage 1 divergence for this query is $0.188$. If the selected blocks are 0 and 2, the renormalized teacher is $(0.5, 0.5)$ and the renormalized indexer is $(0.269, 0.731)$, giving a stage 2 divergence of $0.120$. The stage 2 value is not always the smaller one, because renormalizing can magnify a disagreement between the kept blocks.

## Common mistakes to avoid

- **Mean pooling inside a block.** Averaging dilutes a block that holds one dominant token.
- **Skipping the L1 normalization after pooling.** The pooled values no longer sum to one, so the stage 1 value stops being a KL divergence between two distributions.
- **Reversing the KL direction.** Putting the indexer first penalizes different errors and gives a different loss.
- **Pooling each head separately.** The maximum of a sum differs from the sum of maxima, so pooled per-head targets disagree with the pooled merged row.
- **Slicing stage 1 distributions in stage 2.** Taking the selected entries of the full target and the full softmax without renormalizing leaves both sides summing to less than one.
- **Averaging over every query.** Dividing by $T$ counts queries with no complete block and shrinks both losses.
- **Letting zero teacher terms through.** The product $0\cdot\log 0$ evaluates to nan in floating point unless it is masked to zero.