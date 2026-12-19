# %% [markdown]
# # Association Rules — code
#
# Video: [«Ассоциативные правила», Симулейтив](https://www.youtube.com/watch?v=ii8U9BMXLLM)
# Conspect: [association-rules.md](association-rules.md)
#
# Plan:
# 1. Support and confidence from scratch on the video's 4-transaction example.
# 2. Apriori from scratch (with pruning) on the same example.
# 3. FP-tree + FP-Growth from scratch on the same example.
# 4. The video's code: `transactions.csv` -> Apriori (mlxtend) and FP-Growth -> rules.
# 5. Using the rules as a simple recommender.

# %%
from itertools import combinations
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

pd.set_option('display.width', 140)
pd.set_option('display.max_columns', 20)

FIG_DIR = Path('results/figures'); FIG_DIR.mkdir(parents=True, exist_ok=True)

def save_fig(name):
    """Save the current figure to results/figures/<name>.png and show it (inline in the notebook)."""
    plt.savefig(FIG_DIR / f'{name}.png', dpi=120, bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## 1. Toy example from the video
#
# Items: A = burger, B = cola, C = fries, D = salad. Four transactions:
#
# | # | items |
# |---|---|
# | 1 | burger, cola, fries |
# | 2 | cola, fries |
# | 3 | salad |
# | 4 | burger, fries |

# %%
toy = [
    {'burger', 'cola', 'fries'},
    {'cola', 'fries'},
    {'salad'},
    {'burger', 'fries'},
]

def support(itemset, transactions):
    """supp(I) = (# transactions containing all of I) / (# transactions)"""
    itemset = set(itemset)
    return sum(itemset <= t for t in transactions) / len(transactions)

def confidence(x, y, transactions):
    """conf(X -> Y) = supp(X ∪ Y) / supp(X)  ==  P(Y | X)"""
    return support(set(x) | set(y), transactions) / support(x, transactions)

examples = {
    'supp(burger, fries)': support({'burger', 'fries'}, toy),
    'supp(burger, salad)': support({'burger', 'salad'}, toy),
    'supp(cola)': support({'cola'}, toy),
    'conf(cola -> fries)': confidence({'cola'}, {'fries'}, toy),
    'conf(fries -> cola)': confidence({'fries'}, {'cola'}, toy),
}
for k, v in examples.items():
    print(f'{k:22s} = {v:.3f}')

assert examples['supp(burger, fries)'] == 0.5
assert examples['supp(burger, salad)'] == 0.0
assert examples['supp(cola)'] == 0.5
assert examples['conf(cola -> fries)'] == 1.0
assert abs(examples['conf(fries -> cola)'] - 2/3) < 1e-12

# %% [markdown]
# **Anti-monotonicity** (the property Apriori relies on): if X ⊆ Y then supp(X) ≥ supp(Y).
# Video's example: supp(burger) = 1/2 ≥ supp(burger, cola) = 1/4.
#
# **Brute force is hopeless**: with n items there are 2ⁿ itemsets. For a café menu of 100 items that is ~10³⁰.

# %%
assert support({'burger'}, toy) == 0.5 and support({'burger', 'cola'}, toy) == 0.25
print(f'2**100 = {2**100:.2e} itemsets for a 100-item menu')

# %% [markdown]
# ## 2. Apriori from scratch
#
# Level by level: start with single items, keep only itemsets whose support passes the threshold,
# build (k+1)-candidates only from surviving k-itemsets (every k-subset must be frequent), repeat.
#
# The video uses min support L = 1/4 and keeps an itemset only if **supp > L** (strictly),
# so salad (1/4) and {burger, cola} (1/4) are pruned.
# *Note:* mlxtend's `apriori` keeps `supp >= min_support`, so the equivalent there is any value in (1/4, 1/2], e.g. 0.26.

# %%
def apriori_scratch(transactions, min_support, strict=True, verbose=False):
    ok = (lambda s: s > min_support) if strict else (lambda s: s >= min_support)
    items = sorted({i for t in transactions for i in t})
    level = [frozenset([i]) for i in items]
    frequent = {}
    k = 1
    while level:
        survivors = []
        for c in level:
            s = support(c, transactions)
            if verbose:
                print(f'  level {k}: {sorted(c)} supp={s:.2f} -> {"keep" if ok(s) else "PRUNE"}')
            if ok(s):
                frequent[c] = s
                survivors.append(c)
        # join step: unions of two survivors with size k+1, all of whose k-subsets survived
        surv = set(survivors)
        level = sorted({a | b for a, b in combinations(survivors, 2) if len(a | b) == k + 1
                        and all(frozenset(sub) in surv for sub in combinations(a | b, k))}, key=sorted)
        k += 1
    return frequent

freq_toy = apriori_scratch(toy, min_support=0.25, verbose=True)
print('\nFrequent itemsets:')
for s, v in sorted(freq_toy.items(), key=lambda kv: (len(kv[0]), sorted(kv[0]))):
    print(f'  {sorted(s)}: {v:.2f}')

assert set(freq_toy) == {frozenset(x) for x in [{'burger'}, {'cola'}, {'fries'},
                                                {'burger', 'fries'}, {'cola', 'fries'}]}

# %% [markdown]
# ### Rules from the frequent itemsets
#
# For each frequent itemset with ≥ 2 items, try every split antecedent → consequent and keep rules
# with confidence ≥ min confidence (the video uses 70%).

# %%
def rules_from_itemsets(frequent, min_conf):
    rows = []
    for itemset, s in frequent.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for ante in combinations(sorted(itemset), r):
                ante = frozenset(ante)
                conf = s / frequent[ante]
                rows.append({'antecedent': sorted(ante), 'consequent': sorted(itemset - ante),
                             'support': s, 'confidence': conf, 'kept': conf >= min_conf})
    return pd.DataFrame(rows)

rules_toy = rules_from_itemsets(freq_toy, min_conf=0.7)
display(rules_toy)

# %%
kept = {(tuple(r.antecedent), tuple(r.consequent)) for r in rules_toy.itertuples() if r.kept}
assert kept == {(('burger',), ('fries',)), (('cola',), ('fries',))}
print('Final rules: burger -> fries (100%), cola -> fries (100%)')

# %% [markdown]
# ## 3. FP-Growth from scratch
#
# 1. Count items, sort them by frequency (fries 3, burger 2, cola 2, salad 1).
# 2. Insert each transaction (items in that order) into a prefix tree; shared prefixes share nodes, nodes keep counts.
# 3. For each item from the least frequent up: if it is frequent, collect its *conditional pattern base*
#    (the prefixes leading to it), build a *conditional FP-tree* from them without the item itself, and recurse.
#
# Here the support threshold is a **count** (like the video's library call). supp > 1/4 with 4 transactions = count ≥ 2.

# %%
class Node:
    def __init__(self, item, parent):
        self.item, self.parent, self.count, self.children = item, parent, 0, {}

def build_fp_tree(transactions, min_count, counts=None):
    """transactions: list of (items, weight). Returns (root, header: item -> list of nodes, order)."""
    if counts is None:
        counts = Counter()
        for items, w in transactions:
            for i in items:
                counts[i] += w
    order = {i: (-c, i) for i, c in counts.items() if c >= min_count}
    root, header = Node(None, None), defaultdict(list)
    for items, w in transactions:
        node = root
        for i in sorted((i for i in items if i in order), key=order.get):
            if i not in node.children:
                node.children[i] = Node(i, node)
                header[i].append(node.children[i])
            node = node.children[i]
            node.count += w
    return root, header, counts

def print_tree(node, depth=0):
    for child in node.children.values():
        print('    ' * depth + f'{child.item}:{child.count}')
        print_tree(child, depth + 1)

def fp_growth_scratch(transactions, min_count, suffix=()):
    root, header, counts = build_fp_tree(transactions, min_count)
    found = {}
    for item in sorted(header, key=lambda i: (counts[i], i)):  # least frequent first
        new = suffix + (item,)
        found[frozenset(new)] = counts[item]
        # conditional pattern base: path from root to each node of `item`, weighted by the node count
        base = []
        for node in header[item]:
            path, p = [], node.parent
            while p.item is not None:
                path.append(p.item)
                p = p.parent
            if path:
                base.append((path, node.count))
        found.update(fp_growth_scratch(base, min_count, new))
    return found

toy_w = [(t, 1) for t in toy]
root, header, counts = build_fp_tree(toy_w, min_count=1)
print('Item counts:', dict(counts.most_common()))
print('FP-tree (min_count=1, so salad stays as a separate branch):')
print_tree(root)

fp_toy = fp_growth_scratch(toy_w, min_count=2)
print('\nFrequent itemsets (count >= 2):')
for s, c in sorted(fp_toy.items(), key=lambda kv: (len(kv[0]), sorted(kv[0]))):
    print(f'  {sorted(s)}: {c}')

# cross-check: FP-Growth == Apriori on the toy example
assert set(fp_toy) == set(freq_toy)
assert all(fp_toy[s] / len(toy) == freq_toy[s] for s in fp_toy)
print('\nFP-Growth from scratch == Apriori from scratch ✔')

# %% [markdown]
# ## 4. The video's code on `transactions.csv`
#
# The lesson's file `transactions.csv` has two columns — `transaction_id`, `item_name` — one row per (transaction, item),
# the pair never repeats. It was not published with the video, so **if `data/transactions.csv` is absent the notebook
# generates SYNTHETIC data** with the same format and saves it to `data/synthetic_transactions.csv`.
#
# Planted patterns (the rules the video showed): coffee → cookies, ice cream → bananas, milk → bread,
# apples → bananas, steak → cheese, {oranges, bananas} → apples, wine → steak, {wine, steak} → cheese (always).
# Results on synthetic data only demonstrate the method — they are not real findings.

# %%
DATA_DIR = Path('data'); DATA_DIR.mkdir(exist_ok=True)

def load_or_generate(name, generate, read=pd.read_csv, write=lambda df, p: df.to_csv(p, index=False)):
    """Use data/<name> if it exists; otherwise build synthetic data, save it as data/synthetic_<name>, and say so."""
    real = DATA_DIR / name
    if real.exists():
        print(f'Using real data: {real}')
        return read(real)
    df = generate()
    write(df, DATA_DIR / f'synthetic_{name}')
    print(f'{real} not found -> generated SYNTHETIC data, saved to data/synthetic_{name}. '
          f'Put the real file at {real} and rerun to use it.')
    return df

def generate_transactions(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    base_p = {'bananas': .10, 'ice cream': .06, 'tea': .10, 'oranges': .10, 'apples': .08, 'bread': .14,
              'milk': .10, 'coffee': .10, 'cookies': .04, 'steak': .03, 'cheese': .05, 'wine': .05,
              'eggs': .10, 'butter': .08, 'chicken': .07, 'pasta': .07, 'yogurt': .08, 'water': .12}
    rows = []
    for tid in range(1, n + 1):
        basket = {i for i, p in base_p.items() if rng.random() < p}
        # planted rules
        if 'coffee' in basket and rng.random() < .75: basket.add('cookies')
        if 'ice cream' in basket and rng.random() < .80: basket.add('bananas')
        if 'milk' in basket and rng.random() < .70: basket.add('bread')
        if 'wine' in basket and rng.random() < .80: basket.add('steak')
        if {'wine', 'steak'} <= basket: basket.add('cheese')            # confidence 1
        if 'steak' in basket and rng.random() < .70: basket.add('cheese')
        if 'oranges' in basket and rng.random() < .35: basket.add('bananas')
        if {'oranges', 'bananas'} <= basket and rng.random() < .80: basket.add('apples')
        if 'apples' in basket and rng.random() < .65: basket.add('bananas')
        if not basket:
            basket = {str(rng.choice(['water', 'bread', 'tea', 'eggs']))}  # never empty; staples only, so planted rules aren't diluted
        rows += [(tid, item) for item in sorted(basket)]
    return pd.DataFrame(rows, columns=['transaction_id', 'item_name'])

df = load_or_generate('transactions.csv', generate_transactions)
print(df.shape, '| transactions:', df.transaction_id.nunique(), '| items:', df.item_name.nunique())
assert not df.duplicated(['transaction_id', 'item_name']).any()
display(df.head(10))

# %% [markdown]
# Group by transaction into a list of item lists (the input both algorithms need).

# %%
transactions = df.groupby('transaction_id')['item_name'].apply(list).tolist()
display(transactions[:10])

# %% [markdown]
# ### Apriori (mlxtend)
#
# `TransactionEncoder` turns the lists into a one-hot (True/False) DataFrame: one row per transaction, one column per item.

# %%
te = TransactionEncoder()
onehot = pd.DataFrame(te.fit(transactions).transform(transactions), columns=[str(c) for c in te.columns_])  # plain str: mlxtend 0.25 chokes on np.str_ names
display(onehot.head())

# %% [markdown]
# Support of every single item: how often each product appears in a basket. Items below the
# min-support line can never be part of a frequent itemset (anti-monotonicity), so Apriori drops them first.

# %%
item_support = onehot.mean().sort_values()
ax = item_support.plot.barh(figsize=(7, 5), color='tab:blue')
ax.axvline(0.02, color='tab:red', ls='--', label='min_support = 0.02')
ax.set(title='Item support', xlabel='support (share of transactions)', ylabel='')
ax.legend()
save_fig('01_item_support')

# %% [markdown]
# Frequent itemsets with a minimum support, then rules with a minimum confidence, sorted by support.
# (The exact min_support used for Apriori in the video is not audible in the transcript; 0.02 is used here.
# Min confidence 0.6 matches the value the video used for FP-Growth.)

# %%
freq_ap = apriori(onehot, min_support=0.02, use_colnames=True)
rules_ap = association_rules(freq_ap, metric='confidence', min_threshold=0.6)
rules_ap = rules_ap.sort_values('support', ascending=False)
display(rules_ap[['antecedents', 'consequents', 'support', 'confidence', 'lift']].reset_index(drop=True))

# %% [markdown]
# Every Apriori rule as a point: support (how common) vs confidence (how reliable), coloured by lift
# (how much more likely than chance). The useful rules sit to the upper right with high lift.

# %%
fig, ax = plt.subplots(figsize=(8, 5))
sc = ax.scatter(rules_ap.support, rules_ap.confidence, c=rules_ap.lift, cmap='viridis', s=60, edgecolor='k')
for r in rules_ap.nlargest(6, 'support').itertuples():
    ax.annotate(f"{', '.join(sorted(r.antecedents))} → {', '.join(sorted(r.consequents))}",
                (r.support, r.confidence), fontsize=8, xytext=(4, 4), textcoords='offset points')
fig.colorbar(sc, label='lift')
ax.set(title='Apriori rules: support vs confidence', xlabel='support', ylabel='confidence')
save_fig('02_rules_support_confidence')

# %% [markdown]
# ### FP-Growth
#
# The video used a separate FP-Growth library that takes the raw transaction lists (no one-hot) and a minimum support
# given as a **count** of transactions (5), plus its own rule-generation function with min confidence 0.6
# (this matches `pyfpgrowth.find_frequent_patterns(transactions, 5)` / `generate_association_rules(patterns, 0.6)`).
# `pyfpgrowth` is unmaintained, so here we use mlxtend's `fpgrowth` with the same threshold converted to a fraction.

# %%
min_count = 5
freq_fp = fpgrowth(onehot, min_support=min_count / len(transactions), use_colnames=True)
rules_fp = association_rules(freq_fp, metric='confidence', min_threshold=0.6)
print(f'FP-Growth: {len(freq_fp)} frequent itemsets, {len(rules_fp)} rules '
      f'(Apriori with min_support=0.02: {len(freq_ap)} itemsets, {len(rules_ap)} rules)')
display(rules_fp.sort_values(['confidence', 'support'], ascending=False)[
    ['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(20).reset_index(drop=True))

# %% [markdown]
# How the minimum support threshold controls the search: the number of frequent itemsets and rules
# grows quickly as the threshold drops, which is why choosing it matters.

# %%
thresholds = [min_count / len(transactions), 0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
counts = []
for t in thresholds:
    f = fpgrowth(onehot, min_support=t, use_colnames=True)
    n_rules = len(association_rules(f, metric='confidence', min_threshold=0.6)) if len(f) else 0
    counts.append((t, len(f), n_rules))
counts = pd.DataFrame(counts, columns=['min_support', 'itemsets', 'rules'])
ax = counts.plot(x='min_support', y=['itemsets', 'rules'], marker='o', logy=True, figsize=(7, 4))
ax.set(title='Frequent itemsets and rules vs min_support (min confidence 0.6)',
       xlabel='min_support', ylabel='count (log scale)')
save_fig('03_threshold_sweep')

# %% [markdown]
# A much lower support threshold gives many more itemsets and rules, but the strong ones are the same as Apriori's.
# Cross-check: on the same threshold Apriori and FP-Growth must find identical itemsets.

# %%
ap_same = apriori(onehot, min_support=min_count / len(transactions), use_colnames=True)
key = lambda d: dict(zip(d.itemsets, d.support.round(10)))
assert key(ap_same) == key(freq_fp)
print('Apriori == FP-Growth on the same threshold ✔', len(ap_same), 'itemsets')

# also: our from-scratch FP-Growth agrees with mlxtend on the real-or-synthetic data
scratch = fp_growth_scratch([(set(t), 1) for t in transactions], min_count=int(0.02 * len(transactions)) + 1)
lib = apriori(onehot, min_support=(int(0.02 * len(transactions)) + 1) / len(transactions), use_colnames=True)
assert set(scratch) == set(lib.itemsets)
print('From-scratch FP-Growth == mlxtend ✔', len(scratch), 'itemsets')

# %% [markdown]
# Check that the planted rules were found (only meaningful on synthetic data).

# %%
planted = [({'coffee'}, {'cookies'}), ({'ice cream'}, {'bananas'}), ({'milk'}, {'bread'}),
           ({'apples'}, {'bananas'}), ({'steak'}, {'cheese'}), ({'oranges', 'bananas'}, {'apples'}),
           ({'wine'}, {'steak'}), ({'wine', 'steak'}, {'cheese'})]
idx = {(frozenset(a), frozenset(c)): r for a, c, r in zip(rules_ap.antecedents, rules_ap.consequents,
                                                          rules_ap.itertuples())}
for a, c in planted:
    r = idx.get((frozenset(a), frozenset(c)))
    print(f'{sorted(a)} -> {sorted(c)}: ' + (f'supp={r.support:.3f} conf={r.confidence:.2f}' if r else 'not found'))

# %% [markdown]
# ## 5. Using the rules: a tiny recommender
#
# Given a basket, take the rules whose antecedent is fully in the basket and whose consequent is not,
# and recommend consequents ranked by confidence (then lift).

# %%
def recommend(basket, rules, k=3):
    basket = set(basket)
    hits = rules[rules.antecedents.apply(lambda a: a <= basket) &
                 rules.consequents.apply(lambda c: not (c & basket))]
    hits = hits.sort_values(['confidence', 'lift'], ascending=False)
    out = []
    for c in hits.consequents:
        for item in c:
            if item not in out:
                out.append(item)
    return out[:k]

for b in [['coffee'], ['wine'], ['oranges', 'bananas'], ['milk', 'coffee'], ['tea']]:
    print(f'{b} -> {recommend(b, rules_ap)}')
