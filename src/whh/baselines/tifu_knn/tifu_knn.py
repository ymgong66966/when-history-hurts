"""TIFU-KNN (Temporal-Item-Frequency-based User-KNN, Hu et al., SIGIR 2020)
aligned to KuaiSearch build/v1.1 with strict `< T` causal and `train_only`
fit windows.

Hyperparameters (selected strictly on `part == "dev" & row_type == "purchase"`
and frozen before a single evaluation pass on `part == "test"`):
  - `n_groups` (`m`): number of chronological basket groups
  - `r_g`: across-group temporal decay rate in (0, 1]
  - `r_b`: within-group temporal basket decay rate in (0, 1]
  - `k`: number of nearest neighbors by cosine similarity
  - `alpha`: personal vs neighbor fusion weight (`alpha * personal + (1 - alpha) * neighbor`)
  - `fit_window`: `"causal_lt_t"` (strictly `< session.time_index` purchases) or `"train_only"`
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TifuKnnConfig:
    name: str
    half_life_groups: float = 1.0  # legacy decay spec when r_g is None: r_g = 0.5 ** (1 / half_life_groups)
    n_groups: int = 7              # m: number of chronological groups
    k: int = 50                    # k: number of KNN neighbors
    alpha: float = 0.7             # alpha: personal/neighbor fusion weight
    r_g: float | None = None       # explicit across-group decay rate in (0, 1]; overrides half_life_groups
    r_b: float = 1.0               # within-group basket decay rate in (0, 1]
    fit_window: str = "causal_lt_t"

    @property
    def group_decay_rate(self) -> float:
        if self.r_g is not None:
            return float(self.r_g)
        return float(0.5 ** (1.0 / self.half_life_groups))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "m": int(self.n_groups),
            "n_groups": int(self.n_groups),
            "r_g": round(self.group_decay_rate, 6),
            "r_b": round(float(self.r_b), 6),
            "k": int(self.k),
            "alpha": round(float(self.alpha), 6),
            "fit_window": self.fit_window,
        }


# Legacy presets retained for backward compatibility and included in dev comparison.
PRESETS: tuple[TifuKnnConfig, ...] = (
    TifuKnnConfig(name="tifu_knn_personal_heavy", half_life_groups=3.0, n_groups=10, k=20, alpha=0.7),
    TifuKnnConfig(name="tifu_knn_balanced", half_life_groups=1.0, n_groups=5, k=50, alpha=0.5),
    TifuKnnConfig(name="tifu_knn_slow_decay", half_life_groups=5.0, n_groups=10, k=10, alpha=0.9),
)

# Standard Hu et al. (SIGIR 2020) hyperparameter grid for dev-only selection.
DEFAULT_DEV_M_GRID: tuple[int, ...] = (3, 7, 10)
DEFAULT_DEV_RG_GRID: tuple[float, ...] = (0.5, 0.7, 0.9)
DEFAULT_DEV_RB_GRID: tuple[float, ...] = (0.7, 1.0)
DEFAULT_DEV_K_GRID: tuple[int, ...] = (10, 30, 50, 100)
DEFAULT_DEV_ALPHA_GRID: tuple[float, ...] = (0.3, 0.5, 0.7, 0.9, 1.0)


@dataclass(frozen=True)
class PurchaseBasket:
    time_index: int
    user_key: object
    session_id: object
    part: str
    item_keys: tuple[object, ...]


def _group_index(position_from_most_recent: int, n_events: int, n_groups: int) -> int:
    """position_from_most_recent: 0 = the most recent purchase basket/event.
    Returns a group index in [0, n_groups) where group 0 is the most recent
    group (equal-count chronological bucketing, most recent first)."""
    if n_events <= 0:
        return 0
    group_size = max(1, math.ceil(n_events / n_groups))
    return min(n_groups - 1, position_from_most_recent // group_size)


def compute_vector_from_baskets(
    baskets_ascending: list[tuple[int, tuple[object, ...]]],
    n_groups: int,
    r_g: float,
    r_b: float,
) -> dict[object, float]:
    """Computes a user's L1-normalized TIFU vector from chronological baskets
    `[(time_index, (item_key, ...)), ...]` ordered oldest-to-newest.

    Follows Hu et al. (SIGIR 2020):
      1. Reverse baskets to most-recent-first (`pos = 0` is most recent).
      2. Partition into `m' <= n_groups` chronological groups via `_group_index`.
      3. Within each group `g` of size `x_g`, basket `j` (`j = 0` most recent
         in group `g`) receives within-group weight `(r_b ** j) / x_g`.
      4. Group `g` receives across-group weight `r_g ** g`.
      5. L1-normalize the resulting vector so personal and neighbor vectors lie
         on the probability simplex (sum of item weights == 1).
    """
    n = len(baskets_ascending)
    if n == 0:
        return {}

    groups: dict[int, list[tuple[object, ...]]] = {}
    for pos in range(n):
        _, items = baskets_ascending[n - 1 - pos]  # most recent first
        g = _group_index(pos, n, n_groups)
        groups.setdefault(g, []).append(items)

    raw: dict[object, float] = {}
    for g, group_baskets in groups.items():
        x_g = len(group_baskets)
        g_scale = (r_g ** g) / x_g
        for j, items in enumerate(group_baskets):
            w = g_scale * (r_b ** j)
            for item in items:
                raw[item] = raw.get(item, 0.0) + w

    total = sum(raw.values())
    if total <= 0.0:
        return {}
    return {item: w / total for item, w in raw.items()}


def build_user_vectors(
    train_purchase_rows: list[dict],
    config: TifuKnnConfig,
) -> dict[object, dict[object, float]]:
    """Builds L1-normalized TIFU personal vectors from a static collection of
    purchase rows (`user_key`, `item_key`, `time_index`, optional `session_id`)."""
    by_user_baskets: dict[object, dict[tuple[int, object], list[object]]] = {}
    for idx, row in enumerate(train_purchase_rows):
        u = row["user_key"]
        ti = int(row["time_index"])
        bkey = (ti, row["session_id"]) if "session_id" in row else (ti, idx)
        by_user_baskets.setdefault(u, {}).setdefault(bkey, []).append(row["item_key"])

    r_g = config.group_decay_rate
    r_b = float(config.r_b)
    vectors: dict[object, dict[object, float]] = {}
    for user_key, bmap in by_user_baskets.items():
        ordered = [(bkey[0], tuple(items)) for bkey, items in sorted(bmap.items(), key=lambda kv: kv[0][0])]
        vectors[user_key] = compute_vector_from_baskets(ordered, config.n_groups, r_g=r_g, r_b=r_b)
    return vectors


def _cosine_similarity(a: dict[object, float], b: dict[object, float]) -> float:
    if not a or not b:
        return 0.0
    shared = a.keys() & b.keys()
    if not shared:
        return 0.0
    dot = sum(a[k] * b[k] for k in shared)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class KnnIndex:
    """Precomputed exact KNN neighbor pool over a static set of user vectors."""

    def __init__(self, user_vectors: dict[object, dict[object, float]]):
        self.user_vectors = user_vectors
        self._norms: dict[object, float] = {
            u: math.sqrt(sum(v * v for v in vec.values()))
            for u, vec in user_vectors.items()
            if vec
        }
        self._inverted: dict[object, dict[object, float]] = {}
        for user_key, vec in user_vectors.items():
            for item, weight in vec.items():
                self._inverted.setdefault(item, {})[user_key] = weight

    def neighbors(self, user_key: object, k: int) -> list[tuple[object, float]]:
        """Top-k (neighbor_user_key, cosine_similarity) pairs, excluding self
        and zero-similarity users."""
        if k <= 0:
            return []
        vec = self.user_vectors.get(user_key)
        if not vec:
            return []
        norm_u = self._norms.get(user_key, 0.0)
        if norm_u <= 0.0:
            return []
        dots: dict[object, float] = {}
        for item, w_u in vec.items():
            inv = self._inverted.get(item)
            if inv:
                for other_u, w_v in inv.items():
                    if other_u != user_key:
                        dots[other_u] = dots.get(other_u, 0.0) + w_u * w_v
        scored = [
            (u, dot / (norm_u * self._norms[u]))
            for u, dot in dots.items()
            if dot > 0.0 and self._norms.get(u, 0.0) > 0.0
        ]
        scored.sort(key=lambda t: (-t[1], str(t[0])))
        return scored[:k]


def neighbor_vector(
    user_key: object,
    knn_index: KnnIndex,
    k: int,
) -> dict[object, float]:
    """Similarity-weighted average of the k nearest neighbors' frequency
    vectors (weights = cosine similarity, normalized to sum 1)."""
    pairs = knn_index.neighbors(user_key, k)
    if not pairs:
        return {}
    total_sim = sum(sim for _, sim in pairs)
    if total_sim <= 0.0:
        return {}
    out: dict[object, float] = {}
    for neighbor_key, sim in pairs:
        w = sim / total_sim
        for item, value in knn_index.user_vectors[neighbor_key].items():
            out[item] = out.get(item, 0.0) + w * value
    return out


def score_candidates(
    user_key: object,
    candidate_item_keys: list,
    user_vectors: dict[object, dict[object, float]],
    knn_index: KnnIndex,
    config: TifuKnnConfig,
) -> dict[object, float]:
    """Final TIFU-KNN score per candidate for one session:
    S_i = alpha * personal_i + (1 - alpha) * neighbor_i."""
    personal = user_vectors.get(user_key, {})
    neighbor = neighbor_vector(user_key, knn_index, config.k) if config.alpha < 1.0 else {}
    out: dict[object, float] = {}
    for item in candidate_item_keys:
        out[item] = config.alpha * personal.get(item, 0.0) + (1.0 - config.alpha) * neighbor.get(item, 0.0)
    return out


class CausalTifuEngine:
    """Sweep-line strictly-causal `< T` TIFU-KNN engine.

    Maintains per-user purchase baskets, L1-normalized TIFU vectors, L2 norms,
    and an exact sparse inverted index `item_key -> {user_key: weight}` as
    evaluation timestamp `T` advances monotonically.

    Zero-leakage invariant enforced on every `advance_to(T)` call:
      - Only baskets with `basket.time_index < effective_cutoff` are ever
        ingested (`effective_cutoff = T` for `causal_lt_t`, or
        `min(T, max_time_exclusive)` when capped at `TRAIN_CUTOFF`).
      - Hard assertion: `self.max_ingested_time_index < T` whenever any basket
        has been ingested, and the target session's own `session_id` is never
        present in `self.ingested_session_ids`.
    """

    def __init__(
        self,
        baskets: list[PurchaseBasket],
        n_groups: int,
        r_g: float,
        r_b: float,
        max_time_exclusive: int | None = None,
    ):
        self.baskets = sorted(baskets, key=lambda b: b.time_index)
        self.n_groups = int(n_groups)
        self.r_g = float(r_g)
        self.r_b = float(r_b)
        self.max_time_exclusive = max_time_exclusive

        self._ptr = 0
        self.max_ingested_time_index: int | None = None
        self.ingested_session_ids: set[object] = set()
        self.user_baskets: dict[object, list[tuple[int, tuple[object, ...]]]] = {}
        self.user_vectors: dict[object, dict[object, float]] = {}
        self._norms: dict[object, float] = {}
        self._inverted: dict[object, dict[object, float]] = {}
        self._last_target_time: int | None = None

    def advance_to(self, target_time_index: int) -> None:
        if self._last_target_time is not None and target_time_index < self._last_target_time:
            raise ValueError(
                f"CausalTifuEngine requires non-decreasing target_time_index "
                f"(got {target_time_index} after {self._last_target_time})"
            )
        self._last_target_time = target_time_index

        cutoff = (
            min(target_time_index, self.max_time_exclusive)
            if self.max_time_exclusive is not None
            else target_time_index
        )

        dirty_users: set[object] = set()
        n_baskets = len(self.baskets)
        while self._ptr < n_baskets and self.baskets[self._ptr].time_index < cutoff:
            b = self.baskets[self._ptr]
            self.user_baskets.setdefault(b.user_key, []).append((b.time_index, b.item_keys))
            self.ingested_session_ids.add(b.session_id)
            self.max_ingested_time_index = b.time_index
            dirty_users.add(b.user_key)
            self._ptr += 1

        if self.max_ingested_time_index is not None and self.max_ingested_time_index >= target_time_index:
            raise AssertionError(
                f"TEMPORAL LEAKAGE DETECTED: ingested time_index={self.max_ingested_time_index} "
                f">= target_time_index={target_time_index}"
            )

        for u in dirty_users:
            old_vec = self.user_vectors.get(u)
            if old_vec:
                for item in old_vec:
                    inv = self._inverted.get(item)
                    if inv is not None:
                        inv.pop(u, None)
                        if not inv:
                            del self._inverted[item]
            new_vec = compute_vector_from_baskets(
                self.user_baskets[u],
                n_groups=self.n_groups,
                r_g=self.r_g,
                r_b=self.r_b,
            )
            if new_vec:
                self.user_vectors[u] = new_vec
                self._norms[u] = math.sqrt(sum(v * v for v in new_vec.values()))
                for item, w in new_vec.items():
                    self._inverted.setdefault(item, {})[u] = w
            else:
                self.user_vectors.pop(u, None)
                self._norms.pop(u, None)

    def top_neighbors(self, user_key: object, max_k: int) -> list[tuple[object, float]]:
        if max_k <= 0:
            return []
        vec = self.user_vectors.get(user_key)
        if not vec:
            return []
        norm_u = self._norms.get(user_key, 0.0)
        if norm_u <= 0.0:
            return []
        dots: dict[object, float] = {}
        for item, w_u in vec.items():
            inv = self._inverted.get(item)
            if inv:
                for other_u, w_v in inv.items():
                    if other_u != user_key:
                        dots[other_u] = dots.get(other_u, 0.0) + w_u * w_v
        if not dots:
            return []
        norms = self._norms
        scored = [
            (u, dot / (norm_u * norms[u]))
            for u, dot in dots.items()
            if dot > 0.0 and norms.get(u, 0.0) > 0.0
        ]
        scored.sort(key=lambda t: (-t[1], str(t[0])))
        return scored[:max_k]

    def score_candidates_at_current_time(
        self,
        session_id: object,
        user_key: object,
        candidate_item_keys: list,
        k: int,
        alpha: float,
    ) -> list[float]:
        if session_id in self.ingested_session_ids:
            raise AssertionError(f"SESSION LEAKAGE DETECTED: target session_id={session_id} already ingested")
        personal = self.user_vectors.get(user_key)
        if not personal:
            return [0.0] * len(candidate_item_keys)

        if alpha >= 1.0 or k <= 0:
            return [alpha * personal.get(c, 0.0) for c in candidate_item_keys]

        neighbors = self.top_neighbors(user_key, k)
        if not neighbors:
            return [alpha * personal.get(c, 0.0) for c in candidate_item_keys]

        total_sim = sum(sim for _, sim in neighbors)
        if total_sim <= 0.0:
            return [alpha * personal.get(c, 0.0) for c in candidate_item_keys]

        cand_set = set(candidate_item_keys)
        neigh_cand: dict[object, float] = {}
        u_vecs = self.user_vectors
        for n_user, sim in neighbors:
            w = sim / total_sim
            for item, val in u_vecs[n_user].items():
                if item in cand_set:
                    neigh_cand[item] = neigh_cand.get(item, 0.0) + w * val

        one_minus_a = 1.0 - alpha
        return [
            alpha * personal.get(c, 0.0) + one_minus_a * neigh_cand.get(c, 0.0)
            for c in candidate_item_keys
        ]

    def score_multi_k_alpha_at_current_time(
        self,
        session_id: object,
        user_key: object,
        candidate_item_keys: list,
        k_values: tuple[int, ...],
        alpha_values: tuple[float, ...],
    ) -> dict[tuple[int, float], list[float]]:
        """Computes candidate score vectors for all `(k, alpha)` pairs sharing a
        single `top_neighbors(..., max(k_values))` lookup."""
        if session_id in self.ingested_session_ids:
            raise AssertionError(f"SESSION LEAKAGE DETECTED: target session_id={session_id} already ingested")
        n_cands = len(candidate_item_keys)
        personal = self.user_vectors.get(user_key)
        if not personal:
            zeros = [0.0] * n_cands
            return {(k, a): zeros for k in k_values for a in alpha_values}

        p_vec = [personal.get(c, 0.0) for c in candidate_item_keys]
        need_neighbors = any(a < 1.0 and k > 0 for k in k_values for a in alpha_values)
        max_k = max(k_values) if (k_values and need_neighbors) else 0
        neighbors = self.top_neighbors(user_key, max_k) if max_k > 0 else []

        cand_set = set(candidate_item_keys)
        neigh_by_k: dict[int, list[float]] = {}
        u_vecs = self.user_vectors

        for k in k_values:
            sub = neighbors[:k] if k > 0 else []
            total_sim = sum(sim for _, sim in sub)
            if not sub or total_sim <= 0.0:
                neigh_by_k[k] = [0.0] * n_cands
            else:
                acc: dict[object, float] = {}
                for n_user, sim in sub:
                    w = sim / total_sim
                    for item, val in u_vecs[n_user].items():
                        if item in cand_set:
                            acc[item] = acc.get(item, 0.0) + w * val
                neigh_by_k[k] = [acc.get(c, 0.0) for c in candidate_item_keys]

        out: dict[tuple[int, float], list[float]] = {}
        for k in k_values:
            n_vec = neigh_by_k[k]
            for a in alpha_values:
                if a >= 1.0:
                    out[(k, a)] = p_vec
                else:
                    oma = 1.0 - a
                    out[(k, a)] = [a * p + oma * nv for p, nv in zip(p_vec, n_vec)]
        return out
