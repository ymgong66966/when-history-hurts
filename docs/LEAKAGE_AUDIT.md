# Leakage audit and evaluation protocol

What a result on these three benchmarks is allowed to mean. Two audits caught two leaks, each of
which would have produced a publishable-looking improvement that was invisible in aggregate metrics.
Both are now community gates rather than private fixes.

---

## 1. The three protocols

| | **KuaiSearch v1.1** | **JDsearch** | **Instacart-v2** |
| --- | --- | --- | --- |
| Language | Chinese | Chinese (anonymised tokens) | English |
| Generalization regime | out-of-time | unseen-user | unseen-user |
| Slate length `M` | median 20, max 2,211 | mean ~90, max 200 | fixed 50 |
| Repeat density `rho` | 12.6% | 4.3% | 61.6% |
| TRAP share | 18.41% Blind-Val / 17.70% Blind-Test | 8.25% | 14.11% |
| Development split | Dev-Diag, `n = 5,000` | dev, `n = 17,335` | dev5000, `n = 5,000` |
| Blind split(s) | Blind-Val `n = 15,738`, Blind-Test `n = 19,790` | test `n = 17,033` | test `n = 24,873` |
| Heuristic floor | `Mem+Pop` 0.3477 / 0.3577 | `Mem+Pop (24h)` 0.3516 | `FreqMem+Pop` 0.5851 |
| Causal cut | `time_index < t_cut = 1,546,477` | exact Leave-One-User-Out | train-split-only priors |

**KuaiSearch v1.1.** Funnels, character-bigram BM25 IDF, 128d Word2Vec, and graph statistics are fit
strictly on `t < 1,546,477`, post-warmup `>= 296,285` (138,261 purchase plus 650,000 click-only
sessions). The temporal dev window splits into session-disjoint Dev-Diag (`n = 5,000`) and Blind-Val
(`n = 15,738`, 1,447 shared dev users); Blind-Test (`n = 19,790`) is strictly temporally disjoint.
Base prior `b_s(c) = log(1 + pop) - 0.5 * log(bm25_rk)`.

**JDsearch.** No calendar timestamps, so an 80/10/10 user-disjoint split is enforced
(137,360 / 17,335 / 17,033). Core-39d funnels and 64d TF-IDF SVD vectors are fit on training users
with exact Leave-One-User-Out subtraction (`0.0000%` self-leakage, asserted in
`src/whh/models/moe_ablations/jdsearch_39d/audit.py`), and 24h-causal memory excludes events within
24h of `T_test`.

**Instacart-v2.** Deterministically built from Instacart order histories with zero user overlap
(202,167 / 5,000 / 20,384 / 24,873). Queries are 129 English aisle names over 50-candidate
same-department slates (25 same-aisle plus 25 cross-aisle); categories are coarsened to department
(18-21 values), and no aisle metadata is exposed as a feature.

**Blind discipline.** Architecture search, hyperparameter tuning, and checkpoint selection use the
development split exclusively. Frozen checkpoints are then evaluated **once** on the blind splits
with no feedback into model development. `scripts/eval_pass4_blind.py` enforces this mechanically:

* **Gate 1** — re-derives the causal `< t_cut` Block E caches, checks Dev-Diag parity to
  `max_abs_err < 1e-4`, and SHA-256-locks every Pass-4 feature cache and every checkpoint file.
* **Gate 2** — reloads all 18 frozen checkpoints on the read-only development split, re-verifies
  weight and file digests, and hard-asserts exact MRR parity (`<= 1e-4` drift) per seed and per
  ensemble.

Only after 18/18 pass both gates does a single pure-forward `float32` pass touch Blind-Val and
Blind-Test.

---

## 2. Leak 1 — the cross-split product-key cluster

**What it was.** KuaiSearch ships a cross-split `product_key` that groups items across *all* splits
while leaving 14.46M impression-only items as singletons. Joining on it leaks future test
conversions into training-time item statistics.

**What it cost.** `+0.0207` phantom MRR on RepeatNet — comfortably large enough to look like a
contribution, and completely invisible in any aggregate metric that does not compare against a
leak-free rebuild.

**How it is closed.** Banned at two levels.

*Runtime*: every Parquet read goes through a column whitelist that refuses wildcard reads and
rejects the banned columns outright
(`src/whh/models/components/listwise_core/__init__.py::assert_permitted_parquet_columns`):

```python
BANNED_FILENAMES = {"item_key_map.parquet", "seller_key_map.parquet"}
BANNED_PARQUET_COLUMNS = {
    "product_key", "purchase_product_key", "target_class_product",
    "raw_item_id", "raw_seller_id",
}
```

Any column whose lowercased name merely *contains* `product_key` is also refused, and
`columns=None` raises rather than silently reading everything.

*AST / review*: no module in `whh` names `product_key` outside an assertion, and the model trainers
additionally forbid `torch.load` so that a checkpoint cannot smuggle an ID table back in
(`src/whh/data/kuaisearch/pass4/build_pass4_feature_caches.py`).

**Banned fields.** `product_key` and every derivative; raw `item_id`, `seller_id`, and `user_id`;
`item_key_map.parquet` and `seller_key_map.parquet`. Users are referenced only through
`user_key = sha256("ks-v1:" + str(user_id))[:16]`.

**Eval-only labels.** `cls`, `trap`, `n_positives_in_memory`, and `n_old_in_candidates` are
*metric-slicing labels*, never features and never gate supervision. On Instacart-v2 the Stage-0
cache enforces this at the Parquet column level, so it is structurally impossible for them to enter
`feats_flat` (`src/whh/data/instacart_v2/stage0_build_cache.py`).

**ID tables.** `USRP` carries no learnable category, brand, or seller embedding at all. Stripping
them cut parameters 4.8x (9.1M to 1.9M), removed 7-56% OOV memorization, and *improved* accuracy
(`+48` bps ALL, `+140` bps TRAP) — the embeddings were memorising identity, not learning taste.

---

## 3. Leak 2 — the static Top-K negative-sampler oracle

**What it was.** Truncating sampled negatives to the Top-25 most popular items makes
`P(y = 1 | popularity rank > 25) = 99.66%`. A tree or MLP can then score `0.85` MRR by simply
inverting popularity: anything unpopular is the answer.

**How it is closed.** Instacart-v2 samples negatives from the **full support** under smoothed
popularity, `p(i) ∝ (train_prior_pop[i] + 1)^0.75`, without replacement via exact Gumbel-max, giving
`96.23%` catalog coverage and `P(y = 1 | rank > 25) = 1.39%`.

**The zero-history GBDT probe.** Coverage statistics are necessary but not sufficient, so the
sampler is verified adversarially: train a 50-tree gradient-boosted model on **history-free features
only** and confirm it cannot beat the heuristic floor. On Instacart-v2 it reaches `0.2247` ALL MRR
and `0.0636` on the deep tail — far below the `0.5851` `FreqMem+Pop` floor, so the pool carries no
exploitable popularity oracle. `src/whh/data/instacart_v2/tests/test_v2_anti_oracle.py` holds the
seven assertions:

1. zero user overlap across the four splits;
2. full-support sampling with no Top-K truncation flag set;
3. catalog coverage `>= 96%`;
4. `P(y = 1 | popularity rank > 25) <= 2%`;
5. the zero-history GBDT probe stays below the heuristic floor;
6. one canonical positive per session (`first_pos` by `add_to_cart_order`, then a seeded tie hash),
   with all other items of the same order strictly excluded from the negatives;
7. no aisle metadata and no eval-only label is reachable as a feature.

The deprecated v1 build is **not** shipped: it carried this exact oracle, and keeping it in the
repository would invite accidental use.

---

## 4. Metric conventions

**`first_positive_rank`.** One canonical target per session, so multi-positive slates cannot inflate
a score:

```
r_s = 1 + |{c in C_s : y_hat(c) > y_hat(g_s)}|
```

**`float32` exact analytical tie-breaking.** Scores are compared in `float32` — the precision the
models actually emit. Widening to `float64` before comparing would manufacture an ordering the
ranker never produced. Ties are never broken by slate position or by a random draw. With `n_gt`
candidates strictly above the gold and `n_eq` tied with it (gold included), the gold item is
uniformly distributed over ranks `1 + n_gt .. n_gt + n_eq`, and every metric is the exact mean over
that block:

```
E[1/r] = mean(1/r for r in [1+n_gt, n_gt+n_eq])          # and likewise NDCG@k, R@k
E[r]   = 1 + n_gt + (n_eq - 1) / 2
```

For the discrete heuristics this reduces to the `1 + n_gt + n_eq/2` convention quoted in the paper.
Tie rates are **reported per slice**, not assumed: observed tie rates are below 0.02% for every
neural and tree model, and `scripts/eval_pass4_blind.py` hard-asserts `tie_rate < 1e-3` so that a
collapsed head cannot hide behind a healthy-looking MRR.

**Global-softmax verification.** Every USRP output is asserted to be one log-softmax over the whole
slate (`sum(exp(scores)) == 1` to `1e-3`), with padded slots at exactly zero mass. A disjoint-simplex
mixture fails this assertion by construction — that is the point of Section 4.1, and
`whh.eval.metrics.score_session(..., verify_log_prob_sum=True)` makes it executable.

**Confidence intervals.** All intervals are 1,000x **user-clustered** bootstraps (`seed = 0`).
Sessions are resampled in whole users, because one shopper contributes many correlated sessions and a
session-level bootstrap is anti-conservative. Paired comparisons resample the *difference* in
reciprocal rank on identical sessions, which is what makes `+69 bps [+48, +91]` a claim rather than a
coincidence.

**Slices.** `ALL`, the six disjoint behaviour classes (`repurchase`, `reclick`,
`new_in_bought_category`, `new_in_clicked_category`, `new_category`, `no_history`), and the two
orthogonal slices `TRAP` and `cold_item` (zero training purchases on the target).

**Ensembling.** `Ens-3` is a probability average over three seeds, computed in `float32` after a
per-session log-softmax, and is reported separately from the 3-seed single-model mean so the two are
never conflated.

---

## 5. Anchors every future benchmark should report

1. **`Mem+Pop` or `FreqMem+Pop`.** A zero-training exact-memory heuristic. Across 34 audited papers
   citing JDsearch and KuaiSearch, none reports one; under unified protocols every re-evaluated
   neural PPS model trails it by 0.017 to 0.091 MRR on both Chinese benchmarks.
2. **`No-History`.** The same architecture with every user-history feature zeroed. Without it, the
   TRAP cost of memorization is unmeasurable: `Mem+Pop` cuts TRAP MRR by 34% / 37% / 28% *relative to
   this control*, not in the abstract.
3. **TRAP slices.** Aggregate MRR hides repeat-explore interference entirely, because repeat
   sessions and conflict sessions move in opposite directions.
4. **A zero-history GBDT probe** on every sampled candidate pool.
5. **Standardised `first_positive_rank`** with a reported tie rate.
6. **A ban on cross-split cluster keys and raw item identifiers.**

Reference values for assertions in a reproduction run live in
`src/whh/baselines/heuristics.py::HEURISTIC_REFERENCE`.
