# Ensemble Algorithms — conspect

Source: «Ансамбли алгоритмов» (Ensembles of Algorithms), Симулейтив (Simulative), YouTube, 57:10 — https://www.youtube.com/watch?v=R_DjnBk98EE
Companion code: [ensemble-algorithms.ipynb](ensemble-algorithms.ipynb) · [ensemble-algorithms.py](ensemble-algorithms.py)

*The transcript was auto-generated (Russian) and noisy. Formulas, code parameters and metrics were checked against the
whiteboard and notebook shown on screen.*

## Contents
1. [Why a single tree is not enough (0:00)](#1-why-a-single-tree-is-not-enough-000)
2. [Bias and variance (1:30)](#2-bias-and-variance-130)
3. [Decomposing MSE (7:27)](#3-decomposing-mse-727)
4. [Error vs tree depth (15:08)](#4-error-vs-tree-depth-1508)
5. [Bagging (18:00)](#5-bagging-1800)
6. [Random forest (26:29)](#6-random-forest-2629)
7. [Boosting: the idea (28:50)](#7-boosting-the-idea-2850)
8. [Gradient boosting step by step (32:36)](#8-gradient-boosting-step-by-step-3236)
9. [AdaBoost (44:28)](#9-adaboost-4428)
10. [XGBoost (44:57)](#10-xgboost-4457)
11. [CatBoost (47:19)](#11-catboost-4719)
12. [Code walkthrough (49:31)](#12-code-walkthrough-4931)
13. [Cheat sheet](#cheat-sheet)

---

## 1. Why a single tree is not enough (0:00)

Ensembles are the natural next step after decision trees. A single tree has two opposite weaknesses:

| Tree | Problem | Result |
|---|---|---|
| Deep | Can fit complex functions, but memorises the training data (overfits) | large test error |
| Shallow | Too simple to find local patterns (inaccurate) | large test error |

Choosing between them is the **bias–variance trade-off**.

## 2. Bias and variance (1:30)

- **Bias** (смещение): how far the model's average prediction is from the true value.
- **Variance** (разброс): how much the prediction changes when the model is trained on different samples.

The training sample is random, so the trained model's prediction `f(x)` is a random variable. `M` is the expected value
over training samples and `y(x)` is the true value:

```
Bias = M(f(x) − y(x)) = M f(x) − y(x)
Var  = M( (f(x) − M f(x))² )
```

**Target analogy (3:39).** The bull's-eye is the true answer; each dot is the same model trained on another sample.

| | High variance | Low variance |
|---|---|---|
| **High bias** | scattered, away from the centre | tight cluster, away from the centre |
| **Low bias** | scattered around the centre | tight cluster in the centre: the ideal |

![Bias and variance as targets](results/figures/01_bias_variance_targets.png)

## 3. Decomposing MSE (7:27)

Start from the definition, then add and subtract `M f(x)`:

```
MSE = M( (f − y)² )
    = M( ( (f − M f) + (M f − y) )² )
    = M( (f − M f)² )  +  (M f − y)²  +  2·M(f − M f)·(M f − y)
```

- `M f − y` is **not random** (both are fixed numbers for a given x), so it comes out of the expectation.
- The cross term vanishes, because `M(f − M f) = M f − M f = 0`.

What remains, plus the noise in the data:

```
MSE = Bias² + Var + σ²
```

`σ²` is the irreducible error. Only **bias and variance can be reduced**, and ensembles work on one or the other.

## 4. Error vs tree depth (15:08)

As depth (or model complexity in general) grows, bias falls and variance rises. Their sum is U-shaped, and its minimum is
the optimal depth. That minimum does not have to be where the two curves cross.

The notebook measures this on a known function with 200 training samples. The optimum there is depth 4:

![Bias, variance and MSE vs depth](results/figures/02_bias_variance_depth.png)

## 5. Bagging (18:00)

An ensemble combines many base models so that they compensate for each other's errors.
**Bagging = Bootstrap AGGregatING.** It reduces **variance**.

```
            ┌─ bootstrap sample 1 → model a1 ─┐
dataset ────┼─ bootstrap sample 2 → model a2 ─┼──→ average → answer
            └─ bootstrap sample n → model an ─┘
```

**Bootstrap (18:29):** copy random elements of the original dataset into a new one, with replacement, until the sizes match.
The new sample keeps the properties of the original without repeating it exactly.

*Not in the video:* a bootstrap sample contains about 63.2% of the original objects (1 − 1/e).

### 5.1 Why averaging helps (19:26)

Base models `a1 … an`, errors `ε_i(x) = a_i(x) − y(x)`, ensemble `A(x) = (1/n) Σ a_i(x)`.

Average variance of one model:

```
var_1 = (1/n) Σ M(ε_i²) = (1/n) M(Σ ε_i²)
```

Variance of the ensemble (`y` moves inside the sum, so the error of the average is the average of the errors):

```
var_n = M( (A − y)² ) = M( ((1/n) Σ ε_i)² )
      = (1/n²) M(Σ ε_i²)  +  (1/n²) M(Σ_{i≠j} ε_i ε_j)
                             └── covariance = 0 if the models are uncorrelated
```

Therefore:

```
var_n = var_1 / n
```

The more base models, the lower the variance. Bias does not change.

**Two caveats** (*not in the video*):
- `M(ε²)` is really the mean squared error; it equals variance only if the models are unbiased.
- Real bagged trees are trained on overlapping data, so they **are** correlated. With pairwise correlation ρ,
  `var_n = ρ·var_1 + (1 − ρ)·var_1/n`: the first term remains however many trees are added.

![Variance of an averaged ensemble](results/figures/03_averaging_variance.png)

In the notebook, 50 bagged trees cut variance from 0.092 to 0.045, while bias² stays close to zero (0.0010 → 0.0007). That
is a halving, not a 50-fold drop, because the trees are correlated.

![One tree vs bagging](results/figures/04_bagging_vs_single_tree.png)

## 6. Random forest (26:29)

The best-known bagging algorithm.

- The base model `a_i(x)` is a decision tree with **low bias and high variance**, so a fairly **deep** one. Bagging then
  removes the variance.
- Each tree uses a **random subset of features** `m ⊂ M` rather than all of them. Trees focus on different aspects of the
  data, which improves the averaged result.

*Not in the video:* the feature subset is what lowers the correlation ρ between trees. In scikit-learn it is drawn at
**every split** (`max_features`), not once per tree. `RandomForestRegressor` uses all features by default.

**Limitation (28:50):** if the base model's bias is not low to begin with, adding more trees cannot fix it. MSE stays high.
That is the motivation for boosting.

## 7. Boosting: the idea (28:50)

Boosting reduces **bias**. Start with one small tree (low variance, high bias), add a second tree that corrects the first
one's error, then a third that corrects the first two, and so on.

> **Rule:** each new tree corrects the error of the previous ones.

**Painter analogy (31:10):** first a rough sketch with a big brush, then the main objects, then branches and clouds, and
finally raindrops and grass with the smallest brush. Each step adds finer detail to the same picture.

| | Bagging | Boosting |
|---|---|---|
| Reduces | variance | bias |
| Base trees | deep (low bias, high variance) | shallow (high bias, low variance) |
| Training | independent, can run in parallel | sequential |
| Combination | average | weighted sum |

## 8. Gradient boosting step by step (32:36)

The general scheme; the other boosting algorithms are special cases or modifications of it. `l` is the loss function.

1. **Constant start:** `a0 = argmin_α Σ l(y_i, α)`. For MSE this is the mean, `a0 = (1/n) Σ y_i`.
2. **Current ensemble:** `F(x) = a0`.
3. **Anti-gradient of the loss with respect to the model's output** (not its parameters):
   ```
   r_i1 = − ∂l(y_i, f(x_i)) / ∂f(x_i)   at f = F,   i = 1…n
   ```
   For MSE, `l = (f − y)²` and `∂l/∂f = 2(f − y)`, so `r = 2(y − F)`: the residual, up to a factor.
4. **Train a new tree** `a1` on the pairs `(x_i, r_i1)`, so that it approximates the anti-gradient.
5. **Find the step size:** `ρ1 = argmin_ρ Σ l(y_i, F(x_i) + ρ·a1(x_i))`.
6. **Update:** `F(x) := F(x) + ρ1·a1(x)`.
7. **Repeat steps 3–6** N times.

```
F(x) = a0 + ρ1·a1(x) + ρ2·a2(x) + … + ρN·aN(x)
```

**Intuition:** step 6 is a gradient descent step. The function itself plays the role of the parameter, so we move through
function space, with the tree as the (approximate) anti-gradient and ρ as the learning rate.

![Boosting after 0, 1, 3 and 15 trees](results/figures/05_boosting_steps.png)

The notebook implements these seven steps. For MSE every ρ comes out as exactly 0.5: it cancels the 2 in the gradient. The
result matches scikit-learn's `GradientBoostingRegressor` with `learning_rate=1`.

*Not in the video:* variance grows as trees are added, so boosting **can** overfit. In the notebook bias² falls from 0.65 to
0.002 in 5 trees, after which total error rises again. In practice ρ is also multiplied by a small learning rate (0.01–0.3),
and training stops early based on a validation set.

![Bias and variance during boosting](results/figures/06_boosting_bias_variance.png)

## 9. AdaBoost (44:28)

A special case: gradient boosting for classification with the exponential loss, `y ∈ {−1, +1}`:

```
l(y, f) = exp(−y·f(x))
```

*Not in the video:* the size of the anti-gradient, `exp(−y·F)`, is the object's weight, so misclassified objects count for
more in the next round. The best step is `ρ = ½·ln((1 − err)/err)`. The notebook confirms this numerically.

## 10. XGBoost (44:57)

A modification of gradient boosting with many optimisations. The ones covered:

- **Deeper trees**, depth > 3. Classic gradient boosting needs small trees to avoid high variance; XGBoost's extra controls
  allow deeper ones, which speeds up convergence.
- **L1 or L2 regularisation**, which is what makes deeper trees safe.
- **Second-order approximation:** it uses the second derivative of the loss as well as the first, so each step follows the
  shape of the loss more accurately. On the board:
  ```
  r_i = −∂l/∂f        t_i = −∂²l/∂f²
  F_{k+1}(x) = F_k(x) + a^r_{k+1}(x) + ½·a^t_{k+1}(x)
  ```
- **Parallelism** while building trees, and other optimisations.

> **Correction to the video.** It describes training two base models per step, one on `r` and one on `t`. The real library
> trains **one** tree per round and uses both derivatives inside it. For a leaf with gradient sum `G` and second-derivative
> sum `H`, the leaf value is `w = −G / (H + λ)` (λ is the L2 penalty). The notebook reproduces the library's leaf values
> with this formula.

## 11. CatBoost (47:19)

- **Target encoding out of the box** ("Cat" = categorical). Convenient when most features are categorical.
- **Symmetric (oblivious) trees** (симметричные забывчивые деревья): every node on a level checks the same condition.

```
              a > 2
            /       \
        b > 3       b > 3      ← same condition across the level
        /   \       /   \
       o     o     o     o
```

The video gives a depth of 2–3. Such trees make **inference faster** and **generalise better**.

*Not in the video:* the library's default depth is 6. Target encoding is done in an "ordered" way (each row uses only the
rows before it) so that the target does not leak into the feature.

## 12. Code walkthrough (49:31)

### 12.1 Classification: red wine

Two features, `alcohol` and `volatile_acidity`, scaled to 0–1. The target is good vs bad wine.

```python
RandomForestClassifier(100, min_samples_leaf=4, max_depth=10, random_state=42)
XGBClassifier(max_depth=4, max_bin=20, gamma=0.4, alpha=0.5, reg_lambda=1.5)
```

| Parameter | Meaning |
|---|---|
| first argument, `100` | number of trees in the forest |
| `min_samples_leaf` | minimum number of objects in a leaf |
| `max_depth` | deep for the forest (10: low bias, high variance), shallow for boosting (4: low variance) |
| `max_bin` | continuous values are grouped into at most 20 bins: faster, and often generalises better |
| `gamma` | minimum loss reduction needed to make a split |
| `alpha`, `reg_lambda` | L1 and L2 regularisation |

Test set results (320 wines):

| Model | Accuracy (video) | F1 (video) | ROC AUC (video) | F1 (notebook) |
|---|---|---|---|---|
| Decision tree, `max_depth=7` | 0.7625 | 0.774 | 0.829 | 0.774 |
| Random forest | 0.7406 | 0.755 | 0.826 | 0.755 |
| XGBoost | 0.7563 | **0.776** | 0.820 | 0.769 |

- **Number of trees (50:31):** with fewer trees F1 drops, because variance rises. With 1000 instead of 100, F1 stays at 0.755
  and training takes longer: variance was already at its minimum, and bagging cannot reduce bias.
- **Decision regions (53:21):** XGBoost draws a simple map. The forest draws many small regions because its trees are deep.

![Random forest decision regions](results/figures/08_clf_random_forest.png)
![XGBoost decision regions](results/figures/10_clf_xgboost.png)
![F1 vs number of trees](results/figures/09_rf_number_of_trees.png)

### 12.2 Regression: Boston housing (53:49)

Predicts the median house price (`MEDV`, $1000s) from 13 features.

```python
RandomForestRegressor(100, min_samples_leaf=2, max_depth=10, random_state=42)
XGBRegressor(max_depth=4, max_bin=20, gamma=0.4, alpha=0.5, reg_lambda=1.5, enable_categorical=True)
```

| Model | MSE (video) | R² (video) | MSE (notebook) | R² (notebook) |
|---|---|---|---|---|
| Decision tree | not captured | not captured | 8.45 | 0.885 |
| Random forest | 9.107 | 0.876 | 9.13 | 0.876 |
| XGBoost | **6.668** | **0.909** | **5.44** | **0.926** |

*The captions garble the XGBoost result into "R² 99" and "MSE 666"; the screen shows 0.909 and 6.668.*

- **Feature importance (54:18):** an ensemble has many trees, so the information gain of each feature can be averaged over
  all of them. `RM` (rooms per home) and `LSTAT` (% lower-status population) dominate in both models.
- The forest does not beat a well-tuned single tree here. The lecturer notes that this depends on hyperparameter tuning.
- `enable_categorical=True` lets XGBoost handle categorical features itself.

![XGBoost regression](results/figures/13_reg_xgboost.png)

### 12.3 Conclusion (56:36)

Boosting beat the forest on both tasks. Each algorithm has its own area of use, but on these tasks reducing bias paid off
more than reducing variance.

*Not in the video:* these are single small test sets, so close results can be luck. Repeated cross-validation in the
notebook gives:

| Data | Metric | Tree | Forest | XGBoost |
|---|---|---|---|---|
| Wine | F1 | 0.739 ± 0.034 | **0.763 ± 0.030** | 0.751 ± 0.031 |
| Boston | R² | 0.774 ± 0.115 | 0.860 ± 0.043 | **0.871 ± 0.042** |

Both ensembles beat the single tree on average, most clearly on Boston. Forest and XGBoost are too close to separate.

### 12.4 About the data

The video does not name its files or show how they are loaded. The datasets were identified from the column names on screen
and come from OpenML (`wine-quality-red`, `boston`); nothing is synthetic. The target `quality > 5`, the 0–1 scaling and the
split (`test_size=0.2, random_state=42`) are reconstructed. With them, the wine tree and forest reproduce the video's
accuracy and F1. XGBoost differs, possibly because of the version (2.1.1 in the video) or the
categorical column setup, which is not shown.

Full printed output: [results/script_output.txt](results/script_output.txt)

## Cheat sheet

| Concept | Formula / idea |
|---|---|
| Bias | `M f(x) − y(x)`: systematic error |
| Variance | `M((f − M f)²)`: sensitivity to the training sample |
| Error decomposition | `MSE = Bias² + Var + σ²` |
| Bootstrap | sample with replacement up to the original size |
| Bagging | average of models trained on bootstrap samples; `var_n = var_1 / n` if uncorrelated |
| Random forest | bagging + deep trees + random feature subsets |
| Boosting | each new tree corrects the previous ones; reduces bias |
| Gradient boosting | `F := F + ρ·a`, where `a` is trained on `−∂l/∂F` and `ρ` comes from a line search |
| MSE case | `a0` = mean of y, anti-gradient = `2(y − F)` |
| AdaBoost | gradient boosting with `l = exp(−y·f)` |
| XGBoost | second-order, L1/L2, deeper trees, parallel; leaf `w = −G/(H + λ)` |
| CatBoost | built-in target encoding, symmetric trees |
| Tuning the forest | deep trees; more trees never hurt, but gains level off |
| Tuning boosting | shallow trees + regularisation; too many trees overfit |
