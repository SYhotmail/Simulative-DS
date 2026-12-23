# %% [markdown]
# # Ensemble Algorithms — companion code
#
# Lesson: [«Ансамбли алгоритмов», Симулейтив](https://www.youtube.com/watch?v=R_DjnBk98EE) · Notes: [ensemble-algorithms.md](ensemble-algorithms.md)
#
# **Part A** checks the lesson's theory from scratch: bias/variance, bagging, gradient boosting, AdaBoost, XGBoost leaves.
# **Part B** reproduces the video's code: random forest and XGBoost for classification (red wine) and regression (Boston housing).

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from scipy.optimize import minimize_scalar
from sklearn.datasets import fetch_openml
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

DATA_DIR = Path('data'); DATA_DIR.mkdir(exist_ok=True)
FIG_DIR = Path('results/figures'); FIG_DIR.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, RED, INK, GRAY = '#257de0', '#f47230', '#00b894', '#ec4647', '#191919', '#666666'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'axes.axisbelow': True, 'lines.linewidth': 2})


def save_fig(name):
    """Save the current figure to results/figures/<name>.png and show it (inline in the notebook)."""
    plt.savefig(FIG_DIR / f'{name}.png', dpi=120, bbox_inches='tight')
    if plt.get_backend().lower() == 'agg':  # plain script without a display: nothing to show
        plt.close()
    else:
        plt.show()

# %% [markdown]
# ## A1. Four targets: what bias and variance look like
#
# The bull's-eye is the true answer; each dot is the prediction of the same model trained on a different sample.
# The dots are simulated for illustration.

# %%
rng = np.random.default_rng(42)
fig, axes = plt.subplots(2, 2, figsize=(7, 7))
for ax, (title, shift, spread) in zip(axes.flat, [
        ('High bias, high variance', (-0.45, 0.4), 0.22), ('High bias, low variance', (-0.45, 0.4), 0.05),
        ('Low bias, high variance', (0, 0), 0.22), ('Low bias, low variance (ideal)', (0, 0), 0.05)]):
    dots = rng.normal(shift, spread, size=(12, 2))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GRAY))
    ax.scatter(*dots.T, color=RED, s=36, edgecolor='white', zorder=3)
    ax.scatter(0, 0, color=BLUE, s=110, edgecolor='white', zorder=2)
    ax.set(title=title, xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), aspect='equal', xticks=[], yticks=[])
fig.suptitle('Blue = truth, red = predictions after retraining (simulated)')
save_fig('01_bias_variance_targets')

# %% [markdown]
# ## A2. MSE = bias² + variance + σ²
#
# We know the true function here, so both parts can be measured: draw 200 training samples, train a tree on each one,
# then look at the 200 predictions at every test point. This also draws the lesson's "error vs depth" chart.

# %%
SIGMA = 0.3


def true_f(x):
    return np.sin(2 * np.pi * x) + 0.5 * np.sin(6 * np.pi * x)


def make_sample(rng, n=80):
    x = rng.uniform(0, 1, n)
    return x[:, None], true_f(x) + rng.normal(0, SIGMA, n)


x_grid = np.linspace(0.02, 0.98, 150)[:, None]
f_grid = true_f(x_grid.ravel())


def decompose(preds):
    """preds: (n_training_samples, n_points) -> MSE against the noiseless truth, bias², variance (averaged over x)."""
    mean_pred = preds.mean(axis=0)
    return ((preds - f_grid) ** 2).mean(), ((mean_pred - f_grid) ** 2).mean(), preds.var(axis=0).mean()


samples = [make_sample(np.random.default_rng(i)) for i in range(200)]
rows = []
for depth in range(1, 11):
    preds = np.array([DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X, y).predict(x_grid) for X, y in samples])
    mse, bias2, var = decompose(preds)
    assert np.isclose(mse, bias2 + var)  # the cross term really vanishes
    rows.append((depth, bias2, var, bias2 + var + SIGMA ** 2))
bv = pd.DataFrame(rows, columns=['depth', 'bias²', 'variance', 'expected test MSE'])
display(bv.round(4))
best_depth = int(bv.loc[bv['expected test MSE'].idxmin(), 'depth'])
print('Optimal depth:', best_depth)

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
for col, color in [('bias²', BLUE), ('variance', RED), ('expected test MSE', INK)]:
    ax.plot(bv['depth'], bv[col], color=color, marker='o', label=col)
ax.axhline(SIGMA ** 2, color=GRAY, lw=1, ls='--', label='irreducible σ²')
ax.axvline(best_depth, color=GRAY, lw=1, ls=':', label=f'optimal depth = {best_depth}')
ax.set(title='Deeper trees: bias falls, variance grows', xlabel='Tree depth (model complexity)', ylabel='Error', ylim=(0, None))
ax.legend(frameon=False)
save_fig('02_bias_variance_depth')

# %% [markdown]
# ## A3. Bootstrap
#
# Draw elements **with replacement** until the new dataset has the original size. About 1 − 1/e ≈ 63.2% of the
# original objects end up in it; the rest are repeats.

# %%
rng = np.random.default_rng(0)
print('original :', np.arange(10))
for _ in range(3):
    print('bootstrap:', np.sort(rng.integers(0, 10, 10)))
unique_share = np.mean([len(np.unique(rng.integers(0, 1000, 1000))) / 1000 for _ in range(200)])
print(f'Average share of unique objects: {unique_share:.3f}')
assert abs(unique_share - (1 - np.exp(-1))) < 0.005

# %% [markdown]
# ## A4. Averaging n models: var_n = var_1 / n, if the errors are uncorrelated
#
# The lesson's derivation drops the covariance term. With a pairwise error correlation ρ, the general formula is
# `ρ·var_1 + (1 − ρ)·var_1 / n`: the first part never goes away, however many models are added.
# *(The ρ > 0 case is not in the video.)*

# %%
rng = np.random.default_rng(1)
ns = np.array([1, 2, 5, 10, 20, 50, 100])
fig, ax = plt.subplots(figsize=(8, 4.5))
for rho, color in [(0.0, BLUE), (0.3, ORANGE), (0.6, AQUA)]:
    # shared part (sqrt(rho)) + individual part -> unit-variance errors with pairwise correlation rho
    eps = np.sqrt(rho) * rng.normal(size=(20_000, 1)) + np.sqrt(1 - rho) * rng.normal(size=(20_000, 100))
    measured = np.array([(eps[:, :n].mean(axis=1) ** 2).mean() for n in ns])
    theory = rho + (1 - rho) / ns
    assert np.allclose(measured, theory, atol=0.04)
    print(f'rho={rho}: measured', measured.round(3), '| theory', theory.round(3))
    ax.plot(ns, theory, color=color, label=f'ρ = {rho}')
    ax.scatter(ns, measured, color=color, edgecolor='white', s=50, zorder=3)
ax.set(title='Error variance of an averaged ensemble (line = theory, dots = simulation)', xscale='log',
       xlabel='Number of models n (log scale)', ylabel='var_n / var_1', ylim=(0, 1.05))
ax.legend(frameon=False)
save_fig('03_averaging_variance')

# %% [markdown]
# ## A5. Bagging from scratch
#
# Bootstrap → train a deep tree on each sample → average. Expected result: about the same bias, much lower variance.

# %%
def bagging_predict(X, y, X_new, n_trees, rng):
    preds = np.zeros(len(X_new))
    for _ in range(n_trees):
        idx = rng.integers(0, len(X), len(X))  # bootstrap sample
        preds += DecisionTreeRegressor(random_state=0).fit(X[idx], y[idx]).predict(X_new)
    return preds / n_trees


single = np.array([DecisionTreeRegressor(random_state=0).fit(X, y).predict(x_grid) for X, y in samples[:100]])
bagged = np.array([bagging_predict(X, y, x_grid, 50, np.random.default_rng(i)) for i, (X, y) in enumerate(samples[:100])])
bag = pd.DataFrame([decompose(single), decompose(bagged)], columns=['MSE', 'bias²', 'variance'],
                   index=['one deep tree', 'bagging, 50 trees'])
display(bag.round(4))
assert bag.loc['bagging, 50 trees', 'variance'] < bag.loc['one deep tree', 'variance']

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, preds, title in [(axes[0], single, 'One deep tree'), (axes[1], bagged, 'Bagging of 50 deep trees')]:
    ax.plot(x_grid, preds[:15].T, color=BLUE, lw=1, alpha=0.35)
    ax.plot(x_grid, f_grid, color=INK)
    ax.set(title=title, xlabel='x')
axes[0].set_ylabel('Prediction')
axes[0].legend(handles=[Line2D([], [], color=BLUE, lw=1), Line2D([], [], color=INK)],
               labels=['models from 15 training samples', 'true function'], frameon=False)
save_fig('04_bagging_vs_single_tree')

# %% [markdown]
# ## A6. Gradient boosting from scratch
#
# The seven steps from the board, with the MSE loss `l = (f − y)²`:
#
# 1. `a0 = argmin_α Σ l(y_i, α)`, which is the mean of y
# 2. `F = a0`
# 3. anti-gradient `r_i = −∂l/∂f = 2(y_i − F(x_i))`
# 4. train a small tree `a_k` on the pairs `(x_i, r_i)`
# 5. line search: `ρ_k = argmin_ρ Σ l(y_i, F(x_i) + ρ·a_k(x_i))`
# 6. `F := F + ρ_k·a_k`
# 7. repeat steps 3–6 N times

# %%
def boost_fit(X, y, n_rounds, max_depth=2):
    a0 = y.mean()                                       # step 1
    F, trees, rhos = np.full(len(y), a0), [], []        # step 2
    for _ in range(n_rounds):                           # step 7
        r = 2 * (y - F)                                 # step 3
        tree = DecisionTreeRegressor(max_depth=max_depth, random_state=0).fit(X, r)  # step 4
        a = tree.predict(X)
        rho = minimize_scalar(lambda p: ((y - F - p * a) ** 2).sum()).x              # step 5
        F = F + rho * a                                 # step 6
        trees.append(tree); rhos.append(rho)
    return a0, trees, rhos


def boost_predict(model, X, n_rounds=None):
    a0, trees, rhos = model
    return a0 + sum((rho * t.predict(X) for t, rho in zip(trees[:n_rounds], rhos)), np.zeros(len(X)))


X_toy, y_toy = samples[0]
model = boost_fit(X_toy, y_toy, 30)
print('First steps rho:', np.round(model[2][:5], 4))

# %% [markdown]
# ρ is always 0.5. A regression tree already predicts the mean of `2(y − F)` in each leaf, so the best step only cancels
# the 2. That is why libraries train on plain residuals `y − F` for MSE, and our model matches sklearn with
# `learning_rate=1`.

# %%
assert np.allclose(model[2], 0.5, atol=1e-4)
sk = GradientBoostingRegressor(n_estimators=30, max_depth=2, learning_rate=1.0, random_state=0)
sk.fit(X_toy, y_toy)
max_gap = np.abs(sk.predict(x_grid) - boost_predict(model, x_grid)).max()
print(f'Largest difference from sklearn: {max_gap:.2e}')
assert max_gap < 1e-3

# %%
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
for ax, k in zip(axes, [0, 1, 3, 15]):
    ax.scatter(X_toy, y_toy, color=GRAY, s=14, alpha=0.6, label='training data')
    ax.plot(x_grid, f_grid, color=INK, lw=1.2, label='true function')
    ax.plot(x_grid, boost_predict(model, x_grid, k), color=ORANGE, label='ensemble')
    ax.set(title='a0 only (constant)' if k == 0 else f'a0 + {k} tree{"s" * (k > 1)}', xlabel='x')
axes[0].legend(frameon=False, fontsize=8)
save_fig('05_boosting_steps')

# %% [markdown]
# Boosting lowers **bias** round by round, but variance grows, so too many rounds overfit (unlike bagging).
# *(The variance curve is not in the video.)*

# %%
rounds = [0, 1, 2, 3, 5, 8, 12, 20, 30]
models = [boost_fit(X, y, 30) for X, y in samples[:60]]
bb = pd.DataFrame([(k, *decompose(np.array([boost_predict(m, x_grid, k) for m in models]))) for k in rounds],
                  columns=['trees', 'MSE', 'bias²', 'variance'])
display(bb.round(4))
assert bb['bias²'].iloc[-1] < bb['bias²'].iloc[0] / 5

fig, ax = plt.subplots(figsize=(8, 4.5))
for col, color in [('bias²', BLUE), ('variance', RED), ('MSE', INK)]:
    ax.plot(bb['trees'], bb[col], color=color, marker='o', label=col)
ax.set(title='Boosting: every new tree reduces bias', xlabel='Number of trees', ylabel='Error (noise excluded)', ylim=(0, None))
ax.legend(frameon=False)
save_fig('06_boosting_bias_variance')

# %% [markdown]
# ## A7. AdaBoost = gradient boosting with loss `exp(−y·f)`
#
# With y ∈ {−1, +1}, the anti-gradient is `y·exp(−y·F)`: its size is AdaBoost's object weight, so badly classified
# objects weigh more. The line-search step equals AdaBoost's classic `½·ln((1 − err)/err)`.

# %%
rng = np.random.default_rng(3)
X_ab = rng.normal(size=(300, 2))
y_ab = np.where(X_ab.sum(axis=1) + rng.normal(0, 0.7, 300) > 0, 1, -1)
F = np.zeros(300)
for k in range(1, 4):
    antigradient = y_ab * np.exp(-y_ab * F)
    weights = np.abs(antigradient) / np.abs(antigradient).sum()
    stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X_ab, y_ab, sample_weight=weights)
    a = stump.predict(X_ab)
    err = weights[a != y_ab].sum()
    rho = minimize_scalar(lambda p: np.exp(-y_ab * (F + p * a)).sum()).x
    classic = 0.5 * np.log((1 - err) / err)
    F = F + rho * a
    print(f'round {k}: weighted error {err:.3f}, line-search rho {rho:.4f}, AdaBoost formula {classic:.4f}, '
          f'train accuracy {(np.sign(F) == y_ab).mean():.3f}')
    assert np.isclose(rho, classic, atol=1e-4)

# %% [markdown]
# ## A8. XGBoost: how the second derivative is used
#
# The board shows two trees (one for the first derivative, one for the second). The real library builds **one** tree
# per round and uses both derivatives for its leaf values: `w = −G / (H + λ)`, where G and H are the sums of first and
# second derivatives in the leaf. We check that against the library with a one-split tree.
#
# XGBoost's `reg:squarederror` uses ½(f − y)², so g = f − y and h = 1.

# %%
LAMBDA = 1.5
stump = XGBRegressor(n_estimators=1, max_depth=1, learning_rate=1.0, reg_lambda=LAMBDA, base_score=float(y_toy.mean()),
                     tree_method='exact').fit(X_toy, y_toy)
leaf_ids, lib_pred = stump.apply(X_toy).ravel(), stump.predict(X_toy)
g = y_toy.mean() - y_toy
for leaf in np.unique(leaf_ids):
    m = leaf_ids == leaf
    w = -g[m].sum() / (m.sum() + LAMBDA)
    print(f'leaf {int(leaf)}: n={m.sum()}, formula {w:+.4f}, library {lib_pred[m][0] - y_toy.mean():+.4f}')
    assert np.isclose(w, lib_pred[m][0] - y_toy.mean(), atol=1e-4)

# %% [markdown]
# ## A9. CatBoost: the symmetric (oblivious) tree from the board
#
# Every node on a level asks the same question, so a tree is just a lookup table indexed by the answers' bits.
# That is why inference is fast. The leaf values below are made up.

# %%
leaves = np.array([10, 20, 30, 40])
a, b = np.array([1, 1, 5, 5]), np.array([1, 7, 1, 7])
index = 2 * (a > 2) + (b > 3)
display(pd.DataFrame({'a': a, 'b': b, 'a > 2': a > 2, 'b > 3': b > 3, 'leaf index': index, 'prediction': leaves[index]}))

# %% [markdown]
# # Part B. The video's code
#
# ## Data
#
# Both datasets are **real and public**. The video never names its files, but the column names on screen identify them:
#
# - **Red wine quality** (1599 wines): only `alcohol` and `volatile_acidity`, scaled to 0–1. Target: good wine, `quality > 5`.
# - **Boston housing** (506 districts): target `MEDV`, the median house price in $1000s.
#
# The loading code is not shown, so the target threshold, the scaling and the split (`test_size=0.2, random_state=42`)
# are reconstructed. They reproduce the video's tree and forest classification metrics, which confirms them for wine.
#
# The first run downloads from OpenML and saves a CSV in `data/`; later runs use that file.
#
# *Note:* Boston housing was removed from scikit-learn over ethical concerns: feature `B` encodes a racial
# composition assumption. It is used here only to follow the lesson.

# %%
def load_dataset(filename, openml_name):
    """Use data/<filename> if it exists; otherwise fetch the public dataset from OpenML and save it there."""
    path = DATA_DIR / filename
    if not path.exists():
        fetch_openml(openml_name, version=1, as_frame=True).frame.to_csv(path, index=False)
        print(f'Downloaded "{openml_name}" from OpenML -> {path}')
    return pd.read_csv(path)


wine = load_dataset('wine_quality_red.csv', 'wine-quality-red')
boston = load_dataset('boston_housing.csv', 'boston')
print('wine:', wine.shape, '| boston:', boston.shape)
display(wine.head(3)); display(boston.head(3))

# %% [markdown]
# ## B1. Classification: prepare data and helpers
#
# `draw_classifier_plot` and `save_metrics` are the helper names used in the video; their bodies are rewritten here.

# %%
FEATURES = ['alcohol', 'volatile_acidity']
y = (wine['class'] > 5).astype(int)
X_train, X_test, y_train, y_test = train_test_split(wine[FEATURES], y, test_size=0.2, random_state=42)
scaler = MinMaxScaler().fit(X_train)
X_train = pd.DataFrame(scaler.transform(X_train), columns=FEATURES)
X_test = pd.DataFrame(scaler.transform(X_test), columns=FEATURES)
print(f'train {len(X_train)}, test {len(X_test)}, share of good wines {y.mean():.3f}')

result_metrics = []


def save_metrics(name, clf):
    pred, proba = clf.predict(X_test), clf.predict_proba(X_test)[:, 1]
    row = {'Classifier': name, 'Accuracy': accuracy_score(y_test, pred), 'Precision': precision_score(y_test, pred),
           'Recall': recall_score(y_test, pred), 'F1': f1_score(y_test, pred), 'ROC AUC': roc_auc_score(y_test, proba)}
    result_metrics.append(row)
    display(pd.DataFrame([row]).round(4))


def draw_classifier_plot(clf, title, fig_name):
    fig, (ax, ax_roc) = plt.subplots(1, 2, figsize=(12, 5))
    xx, yy = np.meshgrid(np.linspace(-0.1, 1.1, 300), np.linspace(-0.1, 1.1, 300))
    zz = clf.predict(pd.DataFrame({'alcohol': xx.ravel(), 'volatile_acidity': yy.ravel()})).reshape(xx.shape)
    ax.pcolormesh(xx, yy, zz, cmap=ListedColormap(['#fbd5d5', '#cce3fd']), vmin=0, vmax=1, rasterized=True)
    for X_, y_, marker, size in [(X_train, y_train, 'o', 14), (X_test, y_test, 'x', 24)]:
        ax.scatter(X_['alcohol'], X_['volatile_acidity'], c=np.where(y_ == 1, BLUE, RED), marker=marker, s=size, linewidths=1)
    ax.grid(False)
    ax.set(title=f'{title}: decision regions', xlabel='alcohol (scaled)', ylabel='volatile_acidity (scaled)')
    ax.legend(handles=[Line2D([], [], color=c, marker=m, ls='', label=l) for c, m, l in [
        (BLUE, 's', 'good (quality > 5)'), (RED, 's', 'bad'), (GRAY, 'o', 'training data'), (GRAY, 'x', 'test data')]],
        fontsize=8, loc='upper right')
    proba = clf.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax_roc.plot(fpr, tpr, color=BLUE)
    ax_roc.plot([0, 1], [0, 1], color=GRAY, lw=1, ls='--')
    ax_roc.set(title=f'ROC curve, AUC = {roc_auc_score(y_test, proba):.3f}', xlabel='False positive rate', ylabel='True positive rate')
    save_fig(fig_name)

# %% [markdown]
# ## B2. Baseline: a single decision tree (from the previous lesson)

# %%
tree_clf = DecisionTreeClassifier(criterion='gini', min_samples_leaf=3, max_depth=7, min_impurity_decrease=0.00001, random_state=42)
tree_clf.fit(X_train, y_train)
draw_classifier_plot(tree_clf, 'Decision tree', '07_clf_tree')
save_metrics('tree', tree_clf)

# %% [markdown]
# ## B3. Random forest
#
# Bagging needs low-bias, high-variance base models, so the trees are deep (`max_depth=10`).

# %%
random_forest = RandomForestClassifier(100, min_samples_leaf=4, max_depth=10, random_state=42)
random_forest.fit(X_train, y_train)
draw_classifier_plot(random_forest, 'Random forest', '08_clf_random_forest')
save_metrics('random_forest', random_forest)

# %% [markdown]
# **How many trees?** The video tries fewer trees, then 1000: F1 stays the same. Once variance is averaged out,
# more trees cannot help, because bagging does not reduce bias.

# %%
tree_counts, seeds = [1, 3, 10, 30, 100, 300], range(5)
f1s = np.array([[f1_score(y_test, RandomForestClassifier(n, min_samples_leaf=4, max_depth=10, random_state=s, n_jobs=2)
                          .fit(X_train, y_train).predict(X_test)) for s in seeds] for n in tree_counts])
rf_1000 = RandomForestClassifier(1000, min_samples_leaf=4, max_depth=10, random_state=42, n_jobs=2).fit(X_train, y_train)
sweep = pd.DataFrame({'trees': tree_counts, 'mean F1': f1s.mean(axis=1), 'std over seeds': f1s.std(axis=1)})
display(sweep.round(4))
print(f'1000 trees (seed 42): F1 = {f1_score(y_test, rf_1000.predict(X_test)):.4f}')

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.errorbar(tree_counts, f1s.mean(axis=1), yerr=f1s.std(axis=1), color=BLUE, marker='o', capsize=4)
ax.set(title='Random forest: F1 levels off as trees are added (mean ± std, 5 seeds)', xscale='log',
       xlabel='Number of trees (log scale)', ylabel='Test F1')
save_fig('09_rf_number_of_trees')

# %% [markdown]
# ## B4. XGBoost
#
# Boosting reduces bias, so its base trees are shallow. Parameters from the video:
# `max_depth=4`; `max_bin=20` (continuous values are grouped into at most 20 bins); `gamma=0.4` (minimum loss reduction
# for a split); `alpha=0.5` (L1); `reg_lambda=1.5` (L2).

# %%
xgb = XGBClassifier(max_depth=4, max_bin=20, gamma=0.4, alpha=0.5, reg_lambda=1.5)
xgb.fit(X_train, y_train)
draw_classifier_plot(xgb, 'XGBoost', '10_clf_xgboost')
save_metrics('xgb', xgb)

# %% [markdown]
# ### Compared with the video
#
# The tree and forest match. XGBoost differs slightly; the video used version 2.1.1.

# %%
video = pd.DataFrame([('tree', 0.7625, 0.77381, 0.828658), ('random_forest', 0.740625, 0.755162, 0.826003),
                      ('xgb', 0.75625, 0.775862, 0.820476)],
                     columns=['Classifier', 'Accuracy (video)', 'F1 (video)', 'ROC AUC (video)'])
clf_cmp = pd.DataFrame(result_metrics)[['Classifier', 'Accuracy', 'F1', 'ROC AUC']].merge(video, on='Classifier')
print(clf_cmp.round(4).to_string(index=False))

# %% [markdown]
# ## B5. Regression: Boston housing

# %%
CATEGORICAL = ['CHAS', 'RAD']
X = boston.drop(columns='MEDV').astype({c: 'category' for c in CATEGORICAL})
Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, boston['MEDV'], test_size=0.2, random_state=42)
reg_results = []


def eval_regression(name, model, fig_name):
    pred = model.predict(Xr_test)
    mse = mean_squared_error(yr_test, pred)
    row = {'Model': name, 'MSE': mse, 'RMSE': mse ** 0.5, 'MAE': mean_absolute_error(yr_test, pred),
           'MAPE, %': 100 * mean_absolute_percentage_error(yr_test, pred), 'R²': r2_score(yr_test, pred)}
    reg_results.append(row)
    display(pd.DataFrame([row]).round(3))
    imp = pd.Series(model.feature_importances_, index=Xr_test.columns).sort_values()
    fig, (ax, ax_imp) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax.scatter(yr_test, pred, color=BLUE, s=30, edgecolor='white', linewidths=0.5)
    ax.plot([5, 50], [5, 50], color=RED, lw=1.5)
    ax.set(title=f'{name}: predicted vs true price', xlabel='True price, $1000s', ylabel='Predicted price, $1000s')
    ax_imp.barh(imp.index, imp, color=BLUE, height=0.7)
    ax_imp.grid(axis='y', visible=False)
    ax_imp.set(title='Feature importance', xlabel='Importance (sums to 1)')
    fig.tight_layout()
    save_fig(fig_name)

# %% [markdown]
# Baseline tree, then the random forest. `feature_importances_` averages, over all trees, how much the splits on each
# feature reduced the error.

# %%
tree_reg = DecisionTreeRegressor(criterion='squared_error', min_samples_leaf=3, max_depth=7, random_state=42).fit(Xr_train, yr_train)
eval_regression('Decision tree', tree_reg, '11_reg_tree')

rf_reg = RandomForestRegressor(100, min_samples_leaf=2, max_depth=10, random_state=42).fit(Xr_train, yr_train)
eval_regression('Random forest', rf_reg, '12_reg_random_forest')

# %% [markdown]
# XGBoost with the same parameters as before, plus `enable_categorical=True` to handle `category` columns natively.

# %%
xgb_reg = XGBRegressor(max_depth=4, max_bin=20, gamma=0.4, alpha=0.5, reg_lambda=1.5, enable_categorical=True)
xgb_reg.fit(Xr_train, yr_train)
eval_regression('XGBoost', xgb_reg, '13_reg_xgboost')

# %%
reg = pd.DataFrame(reg_results)
reg['MSE (video)'] = [np.nan, 9.107, 6.668]
reg['R² (video)'] = [np.nan, 0.876, 0.909]
print(reg.round(3).to_string(index=False))

# %% [markdown]
# ## B6. Is the ranking reliable? *(not in the video)*
#
# The video compares models on one split with 320 or 102 test objects, where small gaps can be luck.
# Repeated cross-validation (5 folds × 3) gives a steadier picture.

# %%
cv = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
cv_rows = []
for task, scoring, X_, y_, candidates in [
        ('wine', 'f1', wine[FEATURES], y, {'tree': tree_clf, 'forest': random_forest, 'xgboost': xgb}),
        ('boston', 'r2', X, boston['MEDV'], {'tree': tree_reg, 'forest': rf_reg, 'xgboost': xgb_reg})]:
    for name, est in candidates.items():
        s = cross_val_score(est, X_, y_, cv=cv, scoring=scoring)
        cv_rows.append((task, scoring, name, s.mean(), s.std()))
cv_table = pd.DataFrame(cv_rows, columns=['data', 'metric', 'model', 'mean', 'std'])
print(cv_table.round(3).to_string(index=False))

# %% [markdown]
# ## B7. Using the model: predict prices for a few test districts

# %%
sample = Xr_test.head(5)
display(sample[['RM', 'LSTAT', 'CRIM', 'PTRATIO']].assign(
    true_price=yr_test.head(5), forest=rf_reg.predict(sample).round(1), xgboost=xgb_reg.predict(sample).round(1)))
