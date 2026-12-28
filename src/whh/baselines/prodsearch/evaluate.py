"""MRR@200 / P@1 / NDCG@10 evaluation, paired bootstrap by user.

Confirmed by the benchmark on 2026-12-21 (ARMS.md sections 3 and 5):
  - Positive = label>0, i.e. click/cart/purchase, not purchase-only.
    Purchase-only is reported as a supplementary metric alongside the
    main label>0 numbers (`mrr_purchase_only`, `p1_purchase_only`).
  - MRR's denominator is each query's own candidate set
    (`Example.candidate_item_ids`), already deduplicated and capped at
    <=200 by construction (confirmed: mean 89.4, median 90, p10 33,
    p90 144) -- "MRR@200" names the release's own cap, it is not an
    additional truncation this code applies.
  - NDCG@10's primary definition is binary gain (relevant/not, by
    label>0); the graded version (raw label as gain) is reported too,
    as a supplementary number (`ndcg10_graded`).
  - Ties in score are broken with a small, deterministic, fixed-seed
    jitter (`_TIE_BREAK_EPS`), so repeated runs rank identically but a
    model that outputs identical scores for several candidates (e.g.
    an untrained or degenerate model) doesn't always put them in
    candidate-list order.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import Example, is_positive, is_purchase

_TIE_BREAK_EPS = 1e-6


def _score_batch(
    model,
    examples: list[Example],
    item_term_ids: dict[str, list[int]],
    history_limit: int,
    device: str,
) -> list[np.ndarray]:
    """Batched scorer: one forward call for this whole group of examples,
    padding candidates to the group's OWN max count. Callers should pass
    similarly-candidate-sized groups (see `_score_all`'s bucket-by-count
    chunking) so padding a small example up to a much larger one's size
    doesn't waste memory/compute. Returns per-example score arrays, in
    each example's own `candidate_item_ids` order, trimmed back down
    from the batch's padding.
    """
    query_max, item_max = 32, 32
    max_cand = max(len(ex.candidate_item_ids) for ex in examples)

    def pad(terms, max_len):
        terms = terms[:max_len]
        mask = [1] * len(terms) + [0] * (max_len - len(terms))
        return terms + [0] * (max_len - len(terms)), mask

    q_terms_b, q_mask_b = [], []
    hist_terms_b, hist_mask_b, hist_valid_b = [], [], []
    item_terms_b, item_mask_b, n_cand_list = [], [], []
    valid_cands_b: list[list[bool]] = []

    for ex in examples:
        q_terms, q_mask = pad(ex.query_terms, query_max)
        q_terms_b.append(q_terms)
        q_mask_b.append(q_mask)

        hterms, hmasks = [], []
        for item_id in ex.history_item_ids[:history_limit]:
            terms, mask = pad(item_term_ids.get(item_id, []), item_max)
            hterms.append(terms)
            hmasks.append(mask)
        n_hist = len(hterms)
        while len(hterms) < history_limit:
            hterms.append([0] * item_max)
            hmasks.append([0] * item_max)
        hist_terms_b.append(hterms)
        hist_mask_b.append(hmasks)
        hist_valid_b.append([1.0] * n_hist + [0.0] * (history_limit - n_hist))

        iterms, imasks, valid_cands = [], [], []
        for item_id in ex.candidate_item_ids:
            raw_terms = item_term_ids.get(item_id)
            has_meta = bool(raw_terms)
            valid_cands.append(has_meta)
            terms, mask = pad(raw_terms if has_meta else [], item_max)
            iterms.append(terms)
            imasks.append(mask)
        n_cand_list.append(len(iterms))
        valid_cands_b.append(valid_cands)
        while len(iterms) < max_cand:
            iterms.append([0] * item_max)
            imasks.append([0] * item_max)
        item_terms_b.append(iterms)
        item_mask_b.append(imasks)

    batch = {
        "query_terms": torch.tensor(q_terms_b, dtype=torch.long, device=device),
        "query_mask": torch.tensor(q_mask_b, dtype=torch.float, device=device),
        "hist_terms": torch.tensor(hist_terms_b, dtype=torch.long, device=device),
        "hist_mask": torch.tensor(hist_mask_b, dtype=torch.float, device=device),
        "hist_valid": torch.tensor(hist_valid_b, dtype=torch.float, device=device),
        "item_terms": torch.tensor(item_terms_b, dtype=torch.long, device=device),
        "item_mask": torch.tensor(item_mask_b, dtype=torch.float, device=device),
    }
    with torch.no_grad():
        scores = model(batch).cpu().numpy()  # [B, max_cand]
    out_scores: list[np.ndarray] = []
    for i in range(len(examples)):
        sc = scores[i, : n_cand_list[i]].copy()
        valid_mask = np.asarray(valid_cands_b[i], dtype=bool)
        if not valid_mask.all():
            sc[~valid_mask] = -np.inf
        out_scores.append(sc)
    return out_scores


def _score_all(
    model,
    examples: list[Example],
    item_term_ids: dict[str, list[int]],
    history_limit: int,
    device: str,
    batch_size: int = 64,
) -> list[np.ndarray]:
    """Scores every example via `_score_batch`, bucketing by candidate
    count first (so each batch's padding waste stays small -- a 2000-
    candidate outlier and a 5-candidate example never share a batch),
    then scattering results back to the caller's original order. This
    is the "merge into one GPU batched forward" fix (RL direction,
    2026-12-22): `evaluate_examples`/`export_ranks` used to each call
    the old per-example `_score_candidates` once per example
    (batch_size=1, two full passes over `examples` total) -- both now
    go through `score_and_evaluate`, which calls this exactly once.
    """
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].candidate_item_ids))
    scores: list = [None] * len(examples)
    for start in range(0, len(order), batch_size):
        idx_chunk = order[start : start + batch_size]
        chunk = [examples[i] for i in idx_chunk]
        chunk_scores = _score_batch(model, chunk, item_term_ids, history_limit, device)
        for idx, sc in zip(idx_chunk, chunk_scores):
            scores[idx] = sc
    return scores


def score_and_evaluate(
    model,
    examples: list[Example],
    item_term_ids: dict[str, list[int]],
    history_limit: int = 50,
    mrr_k: int | None = 200,
    device: str = "cpu",
    tie_break_seed: int = 0,
    batch_size: int = 64,
    want_ranks: bool = False,
) -> tuple[list["SessionMetrics"], "pd.DataFrame | None"]:
    """One batched-GPU-forward pass serving both `evaluate_examples`'s
    aggregate metrics and `export_ranks`'s per-query rank export, so a
    real run's eval step doesn't score `examples` twice (once per
    function, each at the old batch_size=1). `evaluate_examples`/
    `export_ranks` below are thin wrappers kept for the existing,
    narrower call sites and tests; `cli.py`'s real pipeline calls this
    directly with `want_ranks=True` when `--ranks_out` is set.

    Tie-breaking seed is `tie_break_seed + i`, `i` = the example's own
    0-based position in `examples` -- unchanged from the pre-batching
    version, so rank numbers are identical to before, batching only
    changes how the forward passes are grouped, not the result.
    """
    model.eval()
    qualifying_idx = [
        i
        for i, ex in enumerate(examples)
        if any(is_positive(l) for l in ex.labels) and len(ex.candidate_item_ids) >= 2
    ]
    qualifying_examples = [examples[i] for i in qualifying_idx]
    scores_list = (
        _score_all(model, qualifying_examples, item_term_ids, history_limit, device, batch_size=batch_size)
        if qualifying_examples
        else []
    )

    metrics_out: list[SessionMetrics] = []
    rank_rows: list = [None] * len(examples) if want_ranks else None

    if want_ranks:
        qualifying_set = set(qualifying_idx)
        for i, ex in enumerate(examples):
            if i not in qualifying_set:
                rank_rows[i] = {
                    "session_id": ex.row_index, "user_key": ex.user_key, "best_positive_rank": None, "missing": True,
                }

    for local_i, orig_i in enumerate(qualifying_idx):
        ex = examples[orig_i]
        scores = scores_list[local_i]
        jitter = np.random.default_rng(tie_break_seed + orig_i).uniform(
            -_TIE_BREAK_EPS, _TIE_BREAK_EPS, size=scores.shape
        )
        finite = np.isfinite(scores)
        if finite.all():
            order = np.argsort(-(scores + jitter))
        else:
            perturbed = np.where(finite, -(scores + jitter), np.inf)
            order = np.lexsort((-jitter, perturbed))
        ranked = [ex.candidate_item_ids[j] for j in order]

        positive_ids = {
            item_id for item_id, label in zip(ex.candidate_item_ids, ex.labels) if is_positive(label)
        }
        relevance = dict(zip(ex.candidate_item_ids, ex.labels))
        purchase_ids = {
            item_id for item_id, label in zip(ex.candidate_item_ids, ex.labels) if is_purchase(label)
        }
        mrr_purchase = mrr_at_k(ranked, purchase_ids, mrr_k) if purchase_ids else None
        p1_purchase = precision_at_1(ranked, purchase_ids) if purchase_ids else None

        metrics_out.append(
            SessionMetrics(
                user_key=ex.user_key,
                mrr=mrr_at_k(ranked, positive_ids, mrr_k),
                p1=precision_at_1(ranked, positive_ids),
                ndcg10=ndcg_at_k(ranked, relevance, k=10, binary=True),
                ndcg10_graded=ndcg_at_k(ranked, relevance, k=10, binary=False),
                mrr_purchase_only=mrr_purchase,
                p1_purchase_only=p1_purchase,
            )
        )

        if want_ranks:
            best_rank = next(rank for rank, cid in enumerate(ranked, start=1) if cid in positive_ids)
            rank_rows[orig_i] = {
                "session_id": ex.row_index,
                "user_key": ex.user_key,
                "best_positive_rank": best_rank,
                "missing": False,
            }

    ranks_df = None
    if want_ranks:
        import pandas as pd

        ranks_df = pd.DataFrame(rank_rows, columns=["session_id", "user_key", "best_positive_rank", "missing"])
        ranks_df["session_id"] = ranks_df["session_id"].astype("int64")
        ranks_df["best_positive_rank"] = ranks_df["best_positive_rank"].astype("Int64")
        ranks_df["missing"] = ranks_df["missing"].astype(bool)

    return metrics_out, ranks_df


def export_ranks(
    model,
    examples: list[Example],
    item_term_ids: dict[str, list[int]],
    history_limit: int = 50,
    device: str = "cpu",
    tie_break_seed: int = 0,
    batch_size: int = 64,
) -> "pd.DataFrame":
    """Per-query rank export, one row per `examples` entry (Benchmark's
    schema, 2026-12-22 revision -- supersedes the earlier per-candidate
    version):

        session_id        int64, Example.row_index (0-based position in
                           sessions.parquet, header excluded -- build.py's
                           own row numbering, NOT this dataclass's own
                           `session_id` string column)
        user_key            string
        best_positive_rank  Int64 (nullable), 1-indexed rank of the
                           best-ranked label>0 candidate; null when `missing`
        missing             bool, True if this query was never scored --
                           no candidates returned by the model (<2
                           candidates total, so there is nothing to rank
                           against) or no label>0 candidate at all. These
                           rows are NOT dropped (every `examples` entry gets
                           exactly one output row); downstream MRR
                           computation should exclude `missing` rows from
                           its denominator, mirroring `evaluate_examples`'s
                           own skip condition.

    Thin wrapper over `score_and_evaluate` (kept for existing call
    sites/tests); a real run should call `score_and_evaluate` directly
    with `want_ranks=True` to avoid a second full scoring pass when both
    the aggregate metrics and the rank export are needed.
    """
    _, ranks_df = score_and_evaluate(
        model, examples, item_term_ids, history_limit=history_limit, device=device,
        tie_break_seed=tie_break_seed, batch_size=batch_size, want_ranks=True,
    )
    return ranks_df


def mrr_at_k(ranked_ids: list[str], positive_ids: set[str], k: int | None = None) -> float:
    for rank, item_id in enumerate(ranked_ids[:k] if k else ranked_ids, start=1):
        if item_id in positive_ids:
            return 1.0 / rank
    return 0.0


def precision_at_1(ranked_ids: list[str], positive_ids: set[str]) -> float:
    return 1.0 if ranked_ids and ranked_ids[0] in positive_ids else 0.0


def ndcg_at_k(ranked_ids: list[str], relevance: dict[str, float], k: int = 10, binary: bool = True) -> float:
    def gain(rel: float) -> float:
        return (1.0 if rel > 0 else 0.0) if binary else rel

    dcg = 0.0
    for i, item_id in enumerate(ranked_ids[:k], start=1):
        g = gain(relevance.get(item_id, 0.0))
        if g:
            dcg += g / np.log2(i + 1)
    ideal_gains = sorted((gain(r) for r in relevance.values()), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 1) for i, g in enumerate(ideal_gains, start=1) if g)
    return dcg / idcg if idcg > 0 else 0.0


@dataclass
class SessionMetrics:
    user_key: str
    mrr: float
    p1: float
    ndcg10: float
    ndcg10_graded: float
    mrr_purchase_only: float | None
    p1_purchase_only: float | None


def evaluate_examples(
    model,
    examples: list[Example],
    item_term_ids: dict[str, list[int]],
    history_limit: int = 50,
    mrr_k: int | None = 200,
    device: str = "cpu",
    tie_break_seed: int = 0,
    batch_size: int = 64,
) -> list[SessionMetrics]:
    """Evaluates on every example with >=1 label>0 candidate and >=2
    candidates total. For the "full" set (ARMS.md section 2), this
    filter applied to all built examples reproduces the official
    171,728-query test set (confirmed: it is exactly "sessions with
    >=1 label>0 candidate" out of 173,831 total sessions).

    Thin wrapper over `score_and_evaluate` (kept for existing call
    sites/tests); a real run that also needs `export_ranks`'s output
    should call `score_and_evaluate(..., want_ranks=True)` directly
    instead of calling this and `export_ranks` separately, to avoid
    scoring `examples` twice.
    """
    metrics, _ = score_and_evaluate(
        model, examples, item_term_ids, history_limit=history_limit, mrr_k=mrr_k,
        device=device, tie_break_seed=tie_break_seed, batch_size=batch_size, want_ranks=False,
    )
    return metrics


def aggregate(metrics: list[SessionMetrics]) -> dict:
    if not metrics:
        return {"n": 0, "mrr": None, "p1": None, "ndcg10": None, "ndcg10_graded": None,
                "mrr_purchase_only": None, "p1_purchase_only": None, "n_purchase_only": 0}
    purchase_mrr = [m.mrr_purchase_only for m in metrics if m.mrr_purchase_only is not None]
    purchase_p1 = [m.p1_purchase_only for m in metrics if m.p1_purchase_only is not None]
    return {
        "n": len(metrics),
        "mrr": float(np.mean([m.mrr for m in metrics])),
        "p1": float(np.mean([m.p1 for m in metrics])),
        "ndcg10": float(np.mean([m.ndcg10 for m in metrics])),
        "ndcg10_graded": float(np.mean([m.ndcg10_graded for m in metrics])),
        "mrr_purchase_only": float(np.mean(purchase_mrr)) if purchase_mrr else None,
        "p1_purchase_only": float(np.mean(purchase_p1)) if purchase_p1 else None,
        "n_purchase_only": len(purchase_mrr),
    }


def paired_bootstrap_by_user(
    metrics_a: list[SessionMetrics],
    metrics_b: list[SessionMetrics],
    metric: str = "mrr",
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Paired bootstrap over users: resample users with replacement, each
    resample's statistic is mean_user(mean_session(metric)) for A minus B,
    restricted to users present in both (paired by user, as the task spec
    requires: "paired bootstrap by user").
    """
    by_user_a: dict[str, list[float]] = {}
    for m in metrics_a:
        by_user_a.setdefault(m.user_key, []).append(getattr(m, metric))
    by_user_b: dict[str, list[float]] = {}
    for m in metrics_b:
        by_user_b.setdefault(m.user_key, []).append(getattr(m, metric))

    users = sorted(set(by_user_a) & set(by_user_b))
    if not users:
        return {"users": 0, "delta": None, "ci95": None}

    user_mean_a = np.array([np.mean(by_user_a[u]) for u in users])
    user_mean_b = np.array([np.mean(by_user_b[u]) for u in users])
    observed_delta = float((user_mean_a - user_mean_b).mean())

    rng = np.random.default_rng(seed)
    n = len(users)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[i] = (user_mean_a[idx] - user_mean_b[idx]).mean()

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"users": n, "delta": observed_delta, "ci95": [float(lo), float(hi)]}
