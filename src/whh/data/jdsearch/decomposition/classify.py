"""Build the JDsearch per-query class table and a self-check rank table.

v2 (supersedes the v1 single-gold / ORD-CLICK-only classification that the
first decomposition report shipped). The redo exists because v1 mixed three
different "which item(s) matter" conventions that have to agree for the
class decomposition to be interpretable:

  - MRR (both the official metric and this script's rank columns) scores
    the best-ranked candidate among *all* positives (label > 0), not a
    single chosen "gold".
  - The mem24 ranker's memory flag fires on *any* event type (ORD/CLICK/
    CART/FLW) within the 24h-excluded window, not just ORD/CLICK.
  - v1's target_class/TRAP looked only at a single highest-label "gold"
    item and only at ORD/CLICK history. That let a session get labelled
    e.g. new_category (gold not memorized under ORD/CLICK) while some
    *other* positive candidate -- or the gold itself via a CART/FLW event
    -- was in fact in the mem24 ranker's memory set, which is exactly what
    produced the nonsensical new_category Delta > 0 and the muddied TRAP
    comparison the protocol audit flagged.

v2 therefore classifies against M = the mem24 ranker's own memory set (all
event types, 24h-excluded) and against the *set* of positives, not a single
gold. See README.md "target_class definitions (v2)" for the exact rules.
v1's definitions are kept here only as `legacy_*` functions, used solely to
produce the diagnostic counts the protocol audit asked for (how often v1's
assumptions were violated) -- they do not feed target_class/trap anymore.

Reads user_behavior_data.txt and product_meta_data.txt directly (not the
sessions.parquet/history.parquet build, which drops the final
history_time_list gap to the test query -- see README.md "Why read the raw
file").

Outputs under --output-dir:

  classes.parquet         one row per session. Schema: README.md
                           "classes.parquet (v2)".
  ranks_selfcheck.parquet one row per session: rank_mem24, rank_pop (best
                           rank among all positives) and
                           rank_mem24_purchase_only / rank_pop_purchase_only
                           (best rank among label==3 candidates only, null
                           if the session has none). Matches the rank
                           parquet input schema metrics.py expects.
  diagnostics.json        the v1-inconsistency counts from part 1 of the
                           redo request.

Memory note: everything needed per session already lives on that session's
own row (JDsearch is one row per user, full history inlined) -- no global
per-session dict across users is built, only two flat Counters sized by the
distinct-item count (pop, and per-call local history sets of <=50 items).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from whh.data.jdsearch.parsing import BehaviorRow, ItemRow

MEMORY_WINDOW_SECONDS = 86400  # exclude the last 24h, matching mem24
BOOTSTRAP_SEED = 20261221

CLASSES_SCHEMA = pa.schema(
    [
        ("session_id", pa.int64()),
        ("user_key", pa.string()),
        ("target_class", pa.string()),
        ("trap", pa.bool_()),
        ("has_purchase_candidate", pa.bool_()),
        ("target_class_purchase_only", pa.string()),
        ("trap_purchase_only", pa.bool_()),
        ("n_candidates", pa.int32()),
        ("n_positives", pa.int32()),
        ("n_positives_in_M", pa.int32()),
        ("gold_wid", pa.int64()),
        ("gold_label", pa.float32()),
        ("gold_in_full_M", pa.bool_()),
        ("unknown_category_gold", pa.bool_()),
        ("user_hash_split", pa.string()),
        # legacy (v1, superseded) columns, kept only so the report appendix
        # and diagnostics can show the old numbers / where v1 disagreed
        ("target_class_v1", pa.string()),
        ("trap_v1", pa.bool_()),
        ("trap_v1_overlap_has_positive", pa.bool_()),
    ]
)

RANKS_SCHEMA = pa.schema(
    [
        ("session_id", pa.int64()),
        ("user_key", pa.string()),
        ("rank_mem24", pa.int32()),
        ("rank_pop", pa.int32()),
        ("rank_mem24_purchase_only", pa.int32()),
        ("rank_pop_purchase_only", pa.int32()),
    ]
)


def user_hash_split(user_key: str, train: float = 0.8, dev: float = 0.1) -> str:
    digest = hashlib.sha256(user_key.encode("utf-8")).hexdigest()
    frac = int(digest[:8], 16) / 0xFFFFFFFF
    if frac < train:
        return "train"
    if frac < train + dev:
        return "dev"
    return "test"


def resolve_category(cate_id_3: int, cate_id_2: int) -> int | None:
    if cate_id_3:
        return cate_id_3
    if cate_id_2:
        return cate_id_2
    return None


def load_categories(meta_path: Path) -> dict[int, int | None]:
    """wid -> resolved category id (cate_id_3 falling back to cate_id_2), or
    None if the item has metadata but no non-zero category, i.e. distinct
    from "wid missing from product_meta_data.txt entirely" which callers
    detect via `wid not in categories`."""
    cats: dict[int, int | None] = {}
    with meta_path.open(encoding="utf-8") as f:
        header_checked = False
        for line in f:
            stripped = line.rstrip("\n")
            if not header_checked:
                header_checked = True
                if stripped.startswith("wid\tname"):
                    continue
            if not stripped:
                continue
            row = ItemRow(stripped)
            cats[row.wid] = resolve_category(row.cate_id[2], row.cate_id[1])
    return cats


def _iter_data_lines(behavior_path: Path):
    """Strip the optional header and blank lines, matching build.py's
    iter_data_lines, so session_id (assigned by the caller via enumerate)
    is 0 for the first real data row regardless of whether a header is
    present."""
    with behavior_path.open(encoding="utf-8") as f:
        first = True
        for line in f:
            stripped = line.rstrip("\n")
            if first:
                first = False
                if stripped.startswith("query\tcandidate_wid_list") or stripped.startswith(
                    "candidate"
                ):
                    continue
            if not stripped:
                continue
            yield stripped


def iter_behavior_rows(behavior_path: Path):
    for session_id, stripped in enumerate(_iter_data_lines(behavior_path)):
        yield session_id, BehaviorRow(stripped)


def legacy_classify_v1(cands, labels, pos_idx, gold_i, g, ord_24h, click_24h, categories):
    """v1's single-gold, ORD/CLICK-only classification. Kept only to drive
    the diagnostic counts -- does not feed target_class/trap anymore."""
    if g in ord_24h:
        cls = "repurchase"
    elif g in click_24h:
        cls = "reclick"
    elif not ord_24h and not click_24h:
        cls = "no_history"
    else:
        gc = categories.get(g)
        ord_cats = {categories[w] for w in ord_24h if w in categories and categories[w] is not None}
        click_cats = {categories[w] for w in click_24h if w in categories and categories[w] is not None}
        if gc is not None and gc in ord_cats:
            cls = "new_in_bought"
        elif gc is not None and gc in click_cats:
            cls = "new_in_clicked"
        else:
            cls = "new_category"
    known_24h = ord_24h | click_24h
    trap = bool(known_24h) and any(c in known_24h for c in cands) and g not in known_24h
    overlap_has_positive = False
    if trap:
        overlap = set(cands) & known_24h - {g}
        pos_set = {cands[i] for i in pos_idx}
        overlap_has_positive = bool(overlap & pos_set)
    return cls, trap, overlap_has_positive


def classify_positives(
    positives: list[int],
    positive_types: dict[int, set[str]],
    M: set[int],
) -> tuple[list[int], str | None]:
    """positives-in-M and the strongest event type across them
    (purchase > click > cart/follow), or (fully-in-M list, None) if
    `positives` is empty."""
    in_M = [w for w in positives if w in M]
    if not in_M:
        return in_M, None
    has_ord = any("purchase" in positive_types[w] for w in in_M)
    if has_ord:
        return in_M, "repurchase"
    has_click = any("click" in positive_types[w] for w in in_M)
    if has_click:
        return in_M, "reclick"
    return in_M, "repeat_cart_follow"


def classify_and_rank(
    row: BehaviorRow,
    session_id: int,
    categories: dict[int, int | None],
    pop: collections.Counter,
    noise_rng: np.random.Generator,
):
    """Returns (class_row_dict, ranks_row_dict) or (None, None) if the
    session has no positive-labeled candidate (should not occur under the
    official protocol, counted separately by the caller)."""
    cands = row.candidate_wids
    labels = row.candidate_labels
    pos_idx = [i for i, l in enumerate(labels) if l > 0]
    if not pos_idx:
        return None, None
    purchase_idx = [i for i in pos_idx if labels[i] == 3.0]

    # gold (category-subclass tie-break only, NOT used for repeat/TRAP
    # anymore) = highest-label positive, ties -> first occurrence
    gold_i = max(pos_idx, key=lambda i: (labels[i], -i))
    g = cands[gold_i]
    gold_p_i = max(purchase_idx, key=lambda i: -i) if purchase_idx else None
    g_p = cands[gold_p_i] if gold_p_i is not None else None

    ht = row.history_time
    cum = np.cumsum(ht)
    T = cum[-1]
    ev = cum[:-1]  # elapsed time at each history event, aligned to history_wids

    ord_24h: set[int] = set()
    click_24h: set[int] = set()
    M: set[int] = set()  # all event types, 24h-excluded: the mem24 ranker's own memory set
    types_24h: dict[int, set[str]] = collections.defaultdict(set)
    own = collections.Counter()
    for wid, htype, t in zip(row.history_wids, row.history_types, ev):
        own[wid] += 1
        if T - t >= MEMORY_WINDOW_SECONDS:
            M.add(wid)
            types_24h[wid].add(htype)
            if htype == "purchase":
                ord_24h.add(wid)
            elif htype == "click":
                click_24h.add(wid)

    def category_subclass(gold_wid: int) -> str:
        gc = categories.get(gold_wid)
        ord_cats = {categories[w] for w in ord_24h if w in categories and categories[w] is not None}
        click_cats = {categories[w] for w in click_24h if w in categories and categories[w] is not None}
        if gc is not None and gc in ord_cats:
            return "new_in_bought"
        if gc is not None and gc in click_cats:
            return "new_in_clicked"
        return "new_category"

    positives = [cands[i] for i in pos_idx]
    _, repeat_kind = classify_positives(positives, types_24h, M)
    n_positives_in_M = sum(1 for w in positives if w in M)
    if repeat_kind is not None:
        cls = repeat_kind
    elif not M:
        cls = "no_history"
    else:
        cls = category_subclass(g)
    trap = bool(M) and any(c in M for c in cands) and n_positives_in_M == 0

    has_purchase_candidate = bool(purchase_idx)
    cls_p = None
    trap_p = False
    if has_purchase_candidate:
        purchases = [cands[i] for i in purchase_idx]
        _, repeat_kind_p = classify_positives(purchases, types_24h, M)
        n_purch_in_M = sum(1 for w in purchases if w in M)
        if repeat_kind_p is not None:
            cls_p = repeat_kind_p
        elif not M:
            cls_p = "no_history"
        else:
            cls_p = category_subclass(g_p)
        trap_p = bool(M) and any(c in M for c in cands) and n_purch_in_M == 0

    unknown_gold = g not in categories
    v1_cls, v1_trap, v1_overlap_has_positive = legacy_classify_v1(
        cands, labels, pos_idx, gold_i, g, ord_24h, click_24h, categories
    )

    class_row = dict(
        session_id=session_id,
        user_key=f"user_{session_id}",
        target_class=cls,
        trap=trap,
        has_purchase_candidate=has_purchase_candidate,
        target_class_purchase_only=cls_p,
        trap_purchase_only=trap_p,
        n_candidates=len(cands),
        n_positives=len(pos_idx),
        n_positives_in_M=n_positives_in_M,
        gold_wid=g,
        gold_label=float(labels[gold_i]),
        gold_in_full_M=g in M,
        unknown_category_gold=unknown_gold,
        user_hash_split=user_hash_split(f"user_{session_id}"),
        target_class_v1=v1_cls,
        trap_v1=v1_trap,
        trap_v1_overlap_has_positive=v1_overlap_has_positive,
    )

    noise = noise_rng.random(len(cands)) * 1e-3
    pop_score = np.array([pop[w] - own[w] for w in cands], dtype=np.float64) + noise
    mem_score = np.array([1e9 if w in M else 0.0 for w in cands]) + pop_score

    def best_rank(score: np.ndarray, idx: list[int]) -> int | None:
        if not idx:
            return None
        order = np.argsort(-score)
        rank_of = np.empty(len(score), dtype=np.int64)
        rank_of[order] = np.arange(1, len(score) + 1)
        return int(min(rank_of[i] for i in idx))

    ranks_row = dict(
        session_id=session_id,
        user_key=f"user_{session_id}",
        rank_mem24=best_rank(mem_score, pos_idx),
        rank_pop=best_rank(pop_score, pos_idx),
        rank_mem24_purchase_only=best_rank(mem_score, purchase_idx),
        rank_pop_purchase_only=best_rank(pop_score, purchase_idx),
    )
    return class_row, ranks_row


def summarize_diagnostics(class_rows: list[dict]) -> dict:
    v1_trap_rows = [r for r in class_rows if r["trap_v1"]]
    v1_new_cat_rows = [r for r in class_rows if r["target_class_v1"] == "new_category"]
    n_v1_trap = len(v1_trap_rows)
    n_v1_new_cat = len(v1_new_cat_rows)
    return {
        "v1_trap_n": n_v1_trap,
        "v1_trap_overlap_has_positive_share": round(
            sum(r["trap_v1_overlap_has_positive"] for r in v1_trap_rows) / n_v1_trap, 4
        )
        if n_v1_trap
        else None,
        "v1_trap_gold_in_full_M_share": round(
            sum(r["gold_in_full_M"] for r in v1_trap_rows) / n_v1_trap, 4
        )
        if n_v1_trap
        else None,
        "v1_new_category_n": n_v1_new_cat,
        "v1_new_category_any_positive_in_M_share": round(
            sum(r["n_positives_in_M"] > 0 for r in v1_new_cat_rows) / n_v1_new_cat, 4
        )
        if n_v1_new_cat
        else None,
    }


def run(input_dir: Path, output_dir: Path) -> dict:
    t0 = time.time()

    def log(*a):
        print(round(time.time() - t0), *a, flush=True)

    behavior_path = next(input_dir.glob("user_behavior_data*.txt"))
    meta_path = next(input_dir.glob("product_meta_data*.txt"))

    categories = load_categories(meta_path)
    log("categories loaded", len(categories))

    pop = collections.Counter()
    n_rows = 0
    for _, row in iter_behavior_rows(behavior_path):
        pop.update(row.history_wids)
        n_rows += 1
    log("pop built", "rows", n_rows, "distinct_items", len(pop))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    class_rows, rank_rows = [], []
    no_positive = 0
    for session_id, row in iter_behavior_rows(behavior_path):
        c, r = classify_and_rank(row, session_id, categories, pop, rng)
        if c is None:
            no_positive += 1
            continue
        class_rows.append(c)
        rank_rows.append(r)
        if session_id % 20000 == 0:
            log("session", session_id)

    log("classified", len(class_rows), "no_positive_dropped", no_positive)

    diagnostics = summarize_diagnostics(class_rows)
    log("diagnostics", diagnostics)

    # Exact per-session self-check, not just an aggregate one: whenever no
    # positive candidate is in M, boosting candidates in M can only push a
    # non-positive candidate above the positives, so rank_mem24 >= rank_pop
    # must hold for every such session (mem24 can tie or hurt, never help).
    violations = sum(
        1
        for c, r in zip(class_rows, rank_rows)
        if c["n_positives_in_M"] == 0 and r["rank_mem24"] < r["rank_pop"]
    )
    diagnostics["per_session_no_positive_in_M_rank_violations"] = violations
    log("rank monotonicity check, violations (must be 0):", violations)

    output_dir.mkdir(parents=True, exist_ok=True)
    classes_table = pa.table(
        {k: [r[k] for r in class_rows] for k in (c.name for c in CLASSES_SCHEMA)},
        schema=CLASSES_SCHEMA,
    )
    ranks_table = pa.table(
        {k: [r[k] for r in rank_rows] for k in (c.name for c in RANKS_SCHEMA)},
        schema=RANKS_SCHEMA,
    )
    pq.write_table(classes_table, output_dir / "classes.parquet", compression="zstd")
    pq.write_table(ranks_table, output_dir / "ranks_selfcheck.parquet", compression="zstd")
    json.dump(diagnostics, open(output_dir / "diagnostics.json", "w"), indent=1)
    log("written")

    return {
        "n_sessions": n_rows,
        "n_classified": len(class_rows),
        "no_positive_dropped": no_positive,
        "diagnostics": diagnostics,
        "elapsed_sec": round(time.time() - t0),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    stats = run(args.input_dir, args.output_dir)
    print(stats)


if __name__ == "__main__":
    main()
