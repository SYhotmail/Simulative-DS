# Association Rules — conspect

Source: «Ассоциативные правила» (Association Rules), Симулейтив (Simulative), YouTube, 57:06 — https://www.youtube.com/watch?v=ii8U9BMXLLM
Companion code: [association-rules.ipynb](association-rules.ipynb) · [association-rules.py](association-rules.py)

*Transcript was auto-generated (Russian) and noisy; terms were reconstructed from context.*

## Contents
1. [What is an association rule (0:02)](#1-what-is-an-association-rule-002)
2. [Support (2:55)](#2-support-255)
3. [Confidence (6:18)](#3-confidence-618)
4. [Why brute force does not work (11:47)](#4-why-brute-force-does-not-work-1147)
5. [Apriori (14:32)](#5-apriori-1432)
6. [FP-Growth (34:26)](#6-fp-growth-3426)
7. [Code walkthrough (49:57)](#7-code-walkthrough-4957)
8. [Cheat sheet](#cheat-sheet)

---

## 1. What is an association rule (0:02)

The lesson continues the topic of **recommender systems**. An **association rule** is a statement of the form
"if a basket contains this set of items, it should also contain that item":

```
X → Y        e.g.  {burger} → {fries}
```

A recommender built on such rules is item-based: it learns which products are bought together.

**Running example** (used through the whole lesson). Menu: burger, cola, fries, salad. Four transactions:

| # | Transaction |
|---|---|
| 1 | burger, cola, fries |
| 2 | cola, fries |
| 3 | salad |
| 4 | burger, fries |

Looking at it you can guess rules by eye: burger → recommend fries; cola → recommend fries; salad → recommend nothing.
Real data (marketplaces) has hundreds of thousands to millions of items and millions of transactions, so this has to be
automated with dedicated algorithms.

Later the items are renamed with letters: **A = burger, B = cola, C = fries, D = salad**.

## 2. Support (2:55)

Support (поддержка) of an itemset I = share of transactions that contain all of I:

```
supp(I) = (# transactions containing I) / (# all transactions)
```

It is the empirical probability of seeing the itemset in one transaction.

| Itemset | Transactions containing it | Support |
|---|---|---|
| {burger, fries} | 1, 4 | 2/4 = 0.5 |
| {burger, salad} | none | 0/4 = 0 |
| {cola} | 1, 2 | 2/4 = 0.5 |

## 3. Confidence (6:18)

Confidence (уверенность) of a rule X₁ → X₂:

```
conf(X₁ → X₂) = supp(X₁ ∪ X₂) / supp(X₁)
```

This is exactly a conditional probability, `P(B | A) = P(A ∩ B) / P(A)`: the probability that the basket contains X₂
**given** it already contains X₁. Confidence is directional; support of a pair is not.

| Rule | supp(X₁ ∪ X₂) | supp(X₁) | Confidence |
|---|---|---|---|
| cola → fries | 2/4 | 2/4 | **100%** — whenever there is cola, there are fries |
| fries → cola | 2/4 | 3/4 | **≈ 67%** — fries also appear with a burger without cola (transaction 4) |

## 4. Why brute force does not work (11:47)

One could compute confidence for every possible combination of items and sort. But the number of itemsets is
**2ⁿ** for n items. A café with 100 menu items gives 2¹⁰⁰ ≈ 10³⁰ combinations — impossible in time and memory.
We need algorithms that shrink the search space and only evaluate relevant itemsets.

## 5. Apriori (14:32)

### 5.1 The itemset lattice

For items A, B, C, D build a tree starting from the empty set ∅, adding one item per level:

```
                         ∅
          A         B          C         D
     AB  AC  AD    BC  BD     CD
       ABC  ABD  ACD  BCD
               ABCD
```

It grows exponentially (2ⁿ nodes).

### 5.2 The pruning rule — anti-monotonicity of support (16:27)

```
if X ⊆ Y  then  supp(X) ≥ supp(Y)
```

Adding items can only keep support the same or lower it. Example: supp({burger}) = 2/4 ≥ supp({burger, cola}) = 1/4.

So once a node fails the minimum-support threshold, **the node and all its descendants** can be dropped.
E.g. if D fails, then AD, BD, CD, ABD, ACD, BCD, ABCD all disappear.

### 5.3 Worked example (20:17)

Minimum support **L = 1/4**; a node is kept only if **supp > L** (the video treats `supp ≤ L` as "prune").

| Level | Itemset | Support | Decision |
|---|---|---|---|
| 1 | D (salad) | 1/4 | prune D and everything containing D |
| 1 | C (fries) | 3/4 | keep |
| 1 | B (cola) | 2/4 | keep |
| 1 | A (burger) | 2/4 | keep |
| 2 | AB (burger, cola) | 1/4 | prune AB and ABC |
| 2 | AC (burger, fries) | 2/4 | keep |
| 2 | BC (cola, fries) | 2/4 | keep |

The big tree shrinks to 5 nodes (excluding ∅). These are the **frequent itemsets**: A, B, C, AC, BC.

### 5.4 From frequent itemsets to rules (27:48)

Single items give no rules (a rule needs at least two items). From each frequent itemset with ≥ 2 items, try every
split into antecedent → consequent and compute confidence:

| Rule | Confidence |
|---|---|
| A → C (burger → fries) | 0.5 / 0.5 = **100%** |
| C → A (fries → burger) | 0.5 / 0.75 ≈ 67% |
| B → C (cola → fries) | 0.5 / 0.5 = **100%** |
| C → B (fries → cola) | 0.5 / 0.75 ≈ 67% |

Apply a **minimum confidence**, e.g. 70% → only **burger → fries** and **cola → fries** remain. These are the rules
used for recommendations.

**Limitation:** Apriori is still exponential in the worst case and slow on fast-growing databases with many items and
transactions. In practice FP-Growth is used more often.

## 6. FP-Growth (34:26)

FP-Growth (Frequent Pattern Growth) is based on a **prefix tree** (FP-tree) that stores the whole transaction
database in compressed form — the tree and the transaction list are interchangeable.

### 6.1 Building the FP-tree

1. Count each item and sort descending: **C (fries) 3, A (burger) 2, B (cola) 2, D (salad) 1**.
2. Insert each transaction with its items in that order. Transactions sharing a prefix share nodes; each node counts
   how many transactions pass through it.

```
(root)
 ├── C:3
 │    ├── A:2
 │    │    └── B:1      ← transaction 1: C, A, B
 │    └── B:1           ← transaction 2: C, B
 │         (A:2 also covers transaction 4: C, A)
 └── D:1                ← transaction 3: salad, isolated node
```

### 6.2 Mining frequent itemsets (40:13)

Go through items from the **least** frequent to the most frequent (D, B, A, C). For each item:

1. Check it meets minimum support; if not, drop that whole branch (D: 1/4 → dropped).
2. Build a **conditional FP-tree**: take only transactions containing the item, remove the item itself, build a new
   prefix tree from what is left.
3. Read new frequent itemsets from the conditional tree, check their support, and recurse until a trivial
   (single-node) tree is left.

| Item | Support | Conditional transactions (item removed) | New frequent itemsets |
|---|---|---|---|
| D (salad) | 1/4 | — | pruned |
| B (cola) | 2/4 | {C, A}, {C} | **CB** (2/4) |
| A (burger) | 2/4 | {C, B}, {C} | **CA** (2/4) |
| C (fries) | 3/4 | {A, B}, {B}, {A} | AB — only 1/4 → removed |

*Note:* the video's spoken account of the B and A steps is somewhat garbled (it mentions "CB" in the A step);
the table follows the standard algorithm, which gives the same final result the video states.

### 6.3 Result (48:31)

Frequent itemsets: **A, B, C, AC, BC** — identical to Apriori. Rule generation and filtering by minimum confidence
are then exactly the same as in 5.4.

## 7. Code walkthrough (49:57)

Both algorithms are taken from ready-made libraries.

1. **Data:** `transactions.csv` with columns `transaction_id`, `item_name`; one row per (transaction, item), the pair
   is unique. First transactions: 1 = bananas, ice cream; 2 = tea; 3 = oranges; 4 = apples, bread, bananas,
   ice cream, oranges.
2. **Group** by `transaction_id` into a list of item lists.
3. **Apriori** (mlxtend):
   - `TransactionEncoder` turns the lists into a one-hot DataFrame: one row per transaction, one True/False column
     per item.
   - `apriori(onehot, min_support=..., use_colnames=True)` → frequent itemsets.
   - `association_rules(..., metric='confidence', min_threshold=...)` → rules with antecedents, consequents,
     support, confidence; sorted by support.
   - Rules shown: coffee → cookies; ice cream → bananas (milkshakes?); milk → bread; apples → bananas;
     steak → cheese; {oranges, bananas} → apples; wine → steak; {wine, steak} → cheese — some with confidence 1.
4. **FP-Growth** (a separate library, matching `pyfpgrowth`):
   - takes the raw lists (no one-hot);
   - minimum support is a **count** of transactions — 5 (like the node counts in the FP-tree);
   - its own rule function, min confidence **0.6**.
   - With these parameters it finds many more rules, but broadly the same ones (coffee → cookies, wine → steak/cheese…).

The exact Apriori `min_support` value is not audible in the transcript.

Conclusion: with such rules one can build meaningful recommenders that often outperform other approaches
(the lecturer's claim).

*Not in the video:* the companion notebook generates a synthetic `transactions.csv` (the real file was not
published) and uses mlxtend's `fpgrowth` instead of the unmaintained `pyfpgrowth`; it also shows **lift**
(`conf(X→Y) / supp(Y)`, > 1 means positive association), which mlxtend reports.

### Results (from the notebook, synthetic data)

![Item support](results/figures/01_item_support.png)
![Apriori rules: support vs confidence](results/figures/02_rules_support_confidence.png)
![Itemsets and rules vs min_support](results/figures/03_threshold_sweep.png)

Full printed output of the script: [results/script_output.txt](results/script_output.txt).

## Cheat sheet

| Concept | Formula / idea |
|---|---|
| Association rule | X → Y: "baskets with X tend to also contain Y" |
| Support | `supp(I) = #transactions ⊇ I / #transactions` |
| Confidence | `conf(X→Y) = supp(X∪Y) / supp(X) = P(Y given X)` |
| Lift (*not in the video*) | `conf(X→Y) / supp(Y)` |
| Brute force | 2ⁿ itemsets — infeasible |
| Anti-monotonicity | `X ⊆ Y ⇒ supp(X) ≥ supp(Y)` → prune a node and all its supersets |
| Apriori | level-wise lattice, prune by min support, then rules by min confidence |
| FP-Growth | FP-tree (items sorted by frequency, shared prefixes), recursive conditional trees, no candidate generation |
| Toy result | frequent: {burger}, {cola}, {fries}, {burger, fries}, {cola, fries}; rules at 70%: burger → fries, cola → fries |
| Libraries | `mlxtend`: `TransactionEncoder`, `apriori`, `fpgrowth`, `association_rules` |
