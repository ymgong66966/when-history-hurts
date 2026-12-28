from whh.baselines.tifu_knn.tifu_knn import (
    KnnIndex,
    TifuKnnConfig,
    build_user_vectors,
    neighbor_vector,
    score_candidates,
)


def test_build_user_vectors_l1_normalized():
    rows = [
        {"user_key": "u1", "item_key": "a", "time_index": 10},
        {"user_key": "u1", "item_key": "a", "time_index": 20},
        {"user_key": "u1", "item_key": "b", "time_index": 30},
    ]
    cfg = TifuKnnConfig(name="t", half_life_groups=1.0, n_groups=3, k=5, alpha=0.5)
    vecs = build_user_vectors(rows, cfg)
    total = sum(vecs["u1"].values())
    assert abs(total - 1.0) < 1e-9


def test_build_user_vectors_recency_weighted():
    # most recent purchase of 'a' should outweigh an older single purchase of 'b'
    # when n_groups is large enough to separate them into different groups.
    rows = [
        {"user_key": "u1", "item_key": "b", "time_index": 1},   # oldest
        {"user_key": "u1", "item_key": "a", "time_index": 100},  # most recent
    ]
    cfg = TifuKnnConfig(name="t", half_life_groups=1.0, n_groups=2, k=5, alpha=0.5)
    vecs = build_user_vectors(rows, cfg)
    assert vecs["u1"]["a"] > vecs["u1"]["b"]


def test_empty_history_gives_empty_vector():
    cfg = TifuKnnConfig(name="t", half_life_groups=1.0, n_groups=5, k=5, alpha=0.5)
    vecs = build_user_vectors([], cfg)
    assert vecs == {}


def test_knn_excludes_self_and_zero_similarity():
    vectors = {
        "u1": {"a": 1.0},
        "u2": {"a": 1.0},
        "u3": {"b": 1.0},  # disjoint support -> similarity 0 with u1
    }
    idx = KnnIndex(vectors)
    neighbors = idx.neighbors("u1", k=5)
    neighbor_users = [u for u, _ in neighbors]
    assert "u1" not in neighbor_users
    assert "u3" not in neighbor_users
    assert "u2" in neighbor_users


def test_neighbor_vector_empty_when_no_neighbors():
    vectors = {"u1": {"a": 1.0}}
    idx = KnnIndex(vectors)
    assert neighbor_vector("u1", idx, k=5) == {}
    assert neighbor_vector("ghost_user", idx, k=5) == {}


def test_score_candidates_never_bought_is_zero():
    cfg = TifuKnnConfig(name="t", half_life_groups=1.0, n_groups=3, k=5, alpha=0.7)
    vectors = {"u1": {"a": 1.0}}
    idx = KnnIndex(vectors)
    scores = score_candidates("u1", ["a", "z"], vectors, idx, cfg)
    assert scores["z"] == 0.0
    assert scores["a"] > 0.0


def test_score_candidates_cold_start_user_all_zero():
    cfg = TifuKnnConfig(name="t", half_life_groups=1.0, n_groups=3, k=5, alpha=0.7)
    vectors = {"u1": {"a": 1.0}}
    idx = KnnIndex(vectors)
    scores = score_candidates("ghost_user", ["a", "z"], vectors, idx, cfg)
    assert scores["a"] == 0.0
    assert scores["z"] == 0.0


def test_alpha_blends_personal_and_neighbor():
    vectors = {
        "u1": {"a": 1.0},
        "u2": {"a": 0.5, "b": 0.5},
    }
    idx = KnnIndex(vectors)
    cfg_personal_only = TifuKnnConfig(name="t", half_life_groups=1.0, n_groups=3, k=5, alpha=1.0)
    cfg_neighbor_only = TifuKnnConfig(name="t", half_life_groups=1.0, n_groups=3, k=5, alpha=0.0)
    personal_scores = score_candidates("u1", ["a", "b"], vectors, idx, cfg_personal_only)
    neighbor_scores = score_candidates("u1", ["a", "b"], vectors, idx, cfg_neighbor_only)
    assert personal_scores["b"] == 0.0
    assert neighbor_scores["b"] > 0.0
