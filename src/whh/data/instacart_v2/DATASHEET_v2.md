# Instacart English Benchmark v2 (`english_bench/build/v2`) — DATASHEET

> **IMPORTANT**: `english_bench/build/v2` supersedes `build/v1` (which is deprecated due to a Top-25 deterministic negative-truncation cliff and exposed `aisle` category metadata; see `build/v1/DEPRECATED_ORACLE_LEAK_USE_V2.md`). **All training and evaluation jobs MUST use `english_bench/build/v2/`.**

## 1. Upstream Source & License
- **Upstream Mirror**: Hugging Face `attik/Instacart-Market-Basket-Analysis` pinned at commit SHA `6acad01ece26a2cd2fb5571b2ddcdcc35962a7ba` (6-file canonical CSV release of *"The Instacart Online Grocery Shopping Dataset 2017"*, Jeremy Stanley et al.).
- **Release Model**: Apache-2.0 deterministic build, anti-oracle audit, and evaluation scripts (`english_bench/build_v2.py`, `english_bench/eval_baselines_v2.py`) + pinned `SHA256SUMS`.

## 2. Explicit Single-Positive (`first_pos`) & Anti-Oracle Candidate Pool Contract (`K = 50`)
1. **Crisp `1 Gold + 49 True Negatives` Single-Positive Standard (`|P_s| == 1` on 100% of Sessions)**:
   - For session $s = (u, N_u, a)$ in one of the `129` qualifying aisles (`|Aisle(a)| >= 35` and `|Dept(d) \ Aisle(a)| >= 35`), user $u$'s purchased items in aisle $a$ during final order $N_u$ are ordered by `(add_to_cart_order ASC, seeded_item_tie_hash ASC)` and the **first added item $g_s$ is selected as the sole positive target** (`sessions.purchased == [g_s]`, and `1` row per session in `labels.parquet`).
   - **Full-Order Exclusion ($O_{u, N_u}$)**: Every item purchased *anywhere* across all aisles/departments in order $N_u$ ($O_{u, N_u}$) is strictly excluded from both negative pools (`0` co-purchased order-$N_u$ items ever appear as negatives).
   - Because `|P_s| == 1` everywhere, `best_positive_rank == first_positive_rank` identically across `SIM`, `RepeatNet`, `DIN`, `DCN-v2`, `CatBoost`, `e5`, and `LLM` rerankers.
2. **Full-Support `(train_prior_pop + 1.0)^0.75` Negative Sampling Without Replacement (Zero Top-K Truncation)**:
   - **24 Same-Aisle Negatives**: Sampled without replacement from the **entire unbought aisle support** $\text{Aisle}(a) \setminus O_{u, N_u}$ with $p(i) \propto (\text{train\_prior\_pop}[i] + 1.0)^{0.75}$ (exact Gumbel-max, seed `[20261222, session_id, 1]`).
   - **25 Sibling-Department Negatives**: Sampled without replacement from the **entire unbought sibling-department support** $(\text{Dept}(d) \setminus \text{Aisle}(a)) \setminus O_{u, N_u}$ with $p(i) \propto (\text{train\_prior\_pop}[i] + 1.0)^{0.75}$ (seed `[20261222, session_id, 2]`).
   - Candidates (`|C_s| == 50`) are uniformly shuffled via `sha256(f"cand:v2:20261222:{session_id}:{item_key}")`; `item_key` (`1..49,688`) is a random seeded permutation uncorrelated with `product_id` or `pop`.
3. **Coarsened `department`-Only Category Metadata (Zero `aisle` Leak)**:
   - `items.parquet`: `title = product_name` **ONLY**; `category_l1 = category_l2 = category_l3 = category_key = department` (`0` `aisle` strings leaked).
   - `user_events.parquet`: `category_key = department`.
   - `sessions.parquet`: `query = aisle_name` (natural English search intent); `query_category = query_category_text = department`; `query_category_in_history` computed at `department` level.
   - `item_key_map.parquet` & `train_prior_pop.parquet`: omit `aisle` and `aisle_id` completely.

## 3. Disjoint Splits & Anti-Oracle Verification Summary
- **Disjoint User Cohorts (`0` Pairwise User Overlap)**:
  - `train`: `202,167` sessions across `104,765` users (`TRAP`: `28,786`, `14.24%`)
  - `dev5000`: `5,000` sessions across `2,595` users (`TRAP`: `701`, `14.02%`)
  - `dev_holdout`: `20,384` sessions across `10,572` users (`TRAP`: `2,795`, `13.71%`)
  - `test`: `24,873` sessions across `12,886` users (`TRAP`: `3,509`, `14.11%`)
- **Verified Anti-Oracle Diagnostics (`reports/leakage_and_integrity_audit.json`)**:
  - **7a Posterior Curve**: $P(y=1 \mid \text{true\_aisle\_pop\_rank} > 25) = 0.013923$ (`TEST`: `0.013932`, down from `0.996621` in `v1`!), smoothly monotonically decreasing across all 7 popularity buckets (`0.0409 -> 0.0246 -> 0.0202 -> 0.0176 -> 0.0146 -> 0.0120 -> 0.0091`), covering **`47,817 / 49,688` (`96.23%` total catalog, `99.94%` eligible-dept catalog)** as negatives (vs `6.72%` in `v1`).
  - **7b Observable Zero-History 50-Tree GBDT (`dev5000`)**: `ALL MRR = 0.2247` (`< 0.25`), `TRAP MRR = 0.1833`, `rank > 25 MRR = 0.0636` (`< 0.18`, down from `0.9974` in `v1`).
  - **7c Adversarial Hidden-Aisle-Oracle 50-Tree GBDT (`dev5000`)**: `ALL MRR = 0.2685` (matching theoretical memoryless `Oracle Within-Aisle K=25 pop MRR = 0.2665`, excess `+0.0020`), `rank > 25 MRR = 0.0795` (`< 0.18`).
