# JDsearch class decomposition

**v2** (supersedes the v1 single-gold / ORD-CLICK-only definitions this
file originally shipped -- see `decomposition.md`'s appendix for why).

Scripts: `classify.py` (build `classes.parquet` + the mem24/pop self-check
rank table + `diagnostics.json`), `metrics.py` (generic: any model's rank
parquet -> per-class MRR + bootstrap CI), `delta_contrib.py` (decompose
mem24's gain over pop into per-class contributions), `gap_decomp.py`
(arithmetic split of mem+pop's gap over published MAI into a popularity
part and a memory part), `samples.py` (5 manually-reviewable examples per
class). `bootstrap.py` holds the shared percentile-bootstrap-by-user
helper.

## Why read the raw file, not sessions.parquet/history.parquet

`jdsearch.build`'s `history.parquet.rel_time` is `cumsum(history_time_list[:n])`
zipped against the `n` history items, which silently drops
`history_time_list`'s final (n+1-th) entry -- the gap from the last history
event to the test query itself. Without that last gap there is no way to
recover "seconds before the test query" for any history event, which is
exactly what the 24h memory-exclusion window needs. `classify.py` therefore
re-parses `user_behavior_data.txt`/`product_meta_data.txt` directly via
`jdsearch.parsing`, the same raw-read approach as the protocol audit's
`scratch/rl_jd_defs.py` (the file CLAIMS.md's three-definition JDsearch
check is built on).

## M: the one memory set everything is defined against

`M` = the set of item wids the user has *any* history event type
(`ORD`/`CLICK`/`CART`/`FLW`) for, with `T - event_time >= 86400` seconds
before the test query (`T` = cumulative `history_time_list` through the
test query). This is exactly the set the `mem24` ranker boosts by `+1e9`.
v1 used a narrower, ORD/CLICK-only set for target_class/TRAP while the
ranker itself used `M` -- that mismatch is what the v2 rewrite fixes;
everything below is defined against `M`, not a narrower set.

## target_class definitions (v2, mutually exclusive, in priority order)

"positives" = every candidate with `label > 0` in the query (not a single
chosen item -- MRR itself scores the best rank among all of them, so
classification has to look at all of them too). "gold" (used only in
steps 5-6 below, for the category match) = the positive with the highest
label, ties broken by first occurrence.

1. `repurchase` -- at least one positive is in `M`, and among the
   positives that are in `M`, at least one has `ORD` among its
   24h-excluded history event types for that wid.
2. `reclick` -- at least one positive is in `M`, not `repurchase`, and
   among the positives in `M` at least one has `CLICK` among its types.
3. `repeat_cart_follow` -- at least one positive is in `M`, not
   `repurchase`/`reclick` (so every positive-in-`M`'s history event types
   for that wid are only `CART`/`FLW`).
4. `no_history` -- no positive is in `M`, and `M` itself is empty.
5. `new_in_bought` -- no positive is in `M`, `M` is non-empty; gold's
   category (`cate_id_3`, falling back to `cate_id_2` when `cate_id_3` is
   0/empty) matches the category of some `ORD`'d item in `M` (a different
   wid).
6. `new_in_clicked` -- same but matching some `CLICK`'d item in `M`
   (different wid, and not already `new_in_bought`).
7. `new_category` -- none of the above. Absorbs JDsearch's
   `unknown_category` case (gold's wid missing from `product_meta_data.txt`)
   -- `classes.parquet` keeps that sub-case visible via
   `unknown_category_gold`.

Steps 5-7 only trigger when **no** positive is anywhere in `M`; in that
case `M`'s `ORD`/`CLICK` subsets (used for the category match) are a
strict subset of `M` and categories are resolved the same way v1 did --
the task's "其余规则不变" instruction.

### purchase-only variant

Same rules, with "positives" restricted to `label == 3.0` candidates
(KuaiSearch's gold is a purchase, so this is the variant comparable to it).
Stored as `target_class_purchase_only`/`trap_purchase_only`, `null`/`False`
when the session has no purchase candidate at all (`has_purchase_candidate
= False`; 151,422 of 171,728 sessions). The purchase-only denominator
(sessions with `has_purchase_candidate = True`) is 20,306, matching
CLAIMS.md's "MRR, purchase only (n = 20,306)" row exactly.

### TRAP (cross-cutting overlay, not an 8th mutually-exclusive class)

```python
trap = bool(M) and any(c in M for c in cands) and n_positives_in_M == 0
```

Generalizes the protocol audit's KuaiSearch step-1 probe
(the protocol audit's KuaiSearch step-1 probe:
`trap = any(c in (hb | hc) for c in cands) and g not in (hb | hc)`) in two
documented ways: (a) KuaiSearch's probe checks a single purchase gold
against `hb|hc`; here the check is "no *positive* (plural) is in `M`",
because a JDsearch query can have several positives of different types
(e.g. a click and a purchase) where KuaiSearch's gold is always the single
purchase; (b) `hb|hc` there is ORD/CLICK-only with no 24h buffer, here it
is `M` (all event types, 24h-excluded), aligned with mem24 and with the
target_class rules above (v1 already made this particular substitution;
v2 additionally swaps the single-gold check for the any-positive check).
Consequence: `trap` is automatically `False` whenever `target_class` is
`repurchase`/`reclick`/`repeat_cart_follow`/`no_history` -- it can only be
`True` under `new_in_bought`/`new_in_clicked`/`new_category`.

### Exact per-session self-check

Whenever `n_positives_in_M == 0`, boosting candidates in `M` by `+1e9` can
only promote a *non*-positive candidate above the positives (no positive
gets the boost), so `rank_mem24 >= rank_pop` must hold for literally every
such session -- not just on average. `classify.py` checks this for all
171,728 sessions and reports the violation count (must be 0) in
`diagnostics.json`'s `per_session_no_positive_in_M_rank_violations`.

## `classes.parquet` schema (v2)

| column | type | meaning |
| --- | --- | --- |
| `session_id` | int64 | row number in the source file (0-based, header excluded) |
| `user_key` | string | `user_{session_id}` |
| `target_class` | string | one of the 7 classes above |
| `trap` | bool | TRAP overlay, see above |
| `has_purchase_candidate` | bool | whether this session has any `label==3.0` candidate |
| `target_class_purchase_only` | string or null | purchase-only variant, null if `has_purchase_candidate` is False |
| `trap_purchase_only` | bool | purchase-only TRAP overlay |
| `n_candidates` | int32 | released candidate count for this query |
| `n_positives` | int32 | candidates with `label > 0` |
| `n_positives_in_M` | int32 | how many positives are in `M` (0 for the `new_*`/`no_history`/TRAP branch) |
| `gold_wid` | int64 | the highest-label positive, used only for the category-match steps 5-6 |
| `gold_label` | float32 | its label (1.0/2.0/3.0) |
| `gold_in_full_M` | bool | diagnostic: is gold itself in `M` (does not drive target_class/trap) |
| `unknown_category_gold` | bool | gold wid missing from `product_meta_data.txt` |
| `user_hash_split` | string | `train`/`dev`/`test`, sha256(user_key)-based 80/10/10; the official held-out subset is `dev`+`test` (34,404 queries, this build gets 34,368) |
| `target_class_v1` | string | superseded v1 classification, kept for diagnostics only |
| `trap_v1` | bool | superseded v1 TRAP, kept for diagnostics only |
| `trap_v1_overlap_has_positive` | bool | diagnostic: among v1-TRAP sessions, was the "trapped" overlap item itself a positive in this query |

## Rank-parquet input schema (`metrics.py`, any model)

| column | type | meaning |
| --- | --- | --- |
| `session_id` | int64 | FK to `classes.parquet.session_id` |
| `user_key` | string, optional | bootstrap-by-user key; defaults to `session_id` if absent (JDsearch has one session per user, so this is exact here) |
| `<rank-col>` | int | 1-indexed rank the model assigns to the best-ranked positive candidate. Name given by `--rank-col` (default `rank`; `classify.py`'s self-check table uses `rank_mem24`/`rank_pop`/`rank_mem24_purchase_only`/`rank_pop_purchase_only`). |

Tie-breaking is the caller's responsibility -- `metrics.py` trusts the rank
column as given; break ties (e.g. tiny seeded noise on score) before
writing this file and document the seed. A session missing from the rank
parquet is excluded from its class's MRR and counted under that class's
`missing`, not scored as a miss.

`metrics.py --class-col`/`--trap-col` select which pair of
`classes.parquet` columns to decompose by (default `target_class`/`trap`;
pass `target_class_purchase_only`/`trap_purchase_only` for the
purchase-only variant, together with `--require-true
has_purchase_candidate` and `--rank-col rank_*_purchase_only`).

## Self-check

`classify.py` writes `ranks_selfcheck.parquet` with `rank_mem24`/`rank_pop`
(and the purchase-only pair) computed by the exact same rankers used for
the class table. Running `metrics.py` against it with `--rank-col
rank_mem24` must reproduce the `ALL` MRR already published in CLAIMS.md
(mem24 MRR-first-positive 0.358 [0.356, 0.360] on all 171,728 queries);
any larger drift signals a bug in the class/rank pipeline itself, not in
whatever external model is later being decomposed. The purchase-only
denominator must be 20,306. The per-session rank-monotonicity check in
`diagnostics.json` must be 0.
