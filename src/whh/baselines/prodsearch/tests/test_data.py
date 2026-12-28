import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


from whh.baselines.prodsearch.fixtures.make_fixture import make as make_fixture
from whh.baselines.prodsearch.data import (
    Example,
    JDsearchTorchDataset,
    assert_no_test_step_leakage,
    build_examples,
    build_training_examples_from_history,
    is_positive,
    is_purchase,
    item_representation_terms,
    item_vocab_terms,
    load_tables,
    parse_numpy_str_list,
    remap_term_ids,
    user_split_groups,
    verify_sha256sums,
)


def test_load_tables_round_trip(tmp_path):
    make_fixture(tmp_path, seed=1)
    tables = load_tables(tmp_path, verify=False)
    assert len(tables.sessions) > 0
    assert len(tables.items) > 0
    assert tables.term_vocab_size > 1


def test_verify_sha256sums_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_sha256sums(tmp_path)


def test_build_examples_history_capped_and_session_scoped(tmp_path):
    make_fixture(tmp_path, seed=2)
    tables = load_tables(tmp_path, verify=False)
    examples = build_examples(tables, history_limit=50)
    assert examples
    for ex in examples:
        assert len(ex.history_item_ids) <= 50


def test_build_examples_skips_empty_query(tmp_path):
    make_fixture(tmp_path, seed=3)
    tables = load_tables(tmp_path, verify=False)
    tables.sessions.at[0, "query_terms"] = []
    examples = build_examples(tables)
    assert all(len(ex.query_terms) > 0 for ex in examples)


def test_build_examples_filters_release_split(tmp_path):
    make_fixture(tmp_path, seed=3)
    tables = load_tables(tmp_path, verify=False)
    n_before = len(tables.sessions)
    tables.sessions.at[0, "release_split"] = "train"

    filtered = build_examples(tables, release_split_only_test=True)
    unfiltered = build_examples(tables, release_split_only_test=False)
    assert len(unfiltered) >= len(filtered)
    assert len(tables.sessions[tables.sessions["release_split"] == "test"]) == n_before - 1


def test_build_examples_history_excludes_non_query_bearing_events(tmp_path):
    make_fixture(tmp_path, seed=42)
    tables = load_tables(tmp_path, verify=False)
    session_id = tables.sessions.iloc[0]["session_id"]
    mask = tables.history["session_id"] == session_id
    # Force every history event for this session to be non-query-bearing.
    tables.history.loc[mask, "query_terms"] = None
    examples = build_examples(tables, release_split_only_test=False)
    # this session's own example (if it survives the non-empty-query
    # filter) must have no history left, since all its history events
    # were forced non-query-bearing
    this_session_row = tables.sessions.iloc[0]
    if list(this_session_row["query_terms"]):
        found = [
            ex
            for ex in examples
            if ex.user_key == this_session_row["user_key"]
            and ex.query_terms == list(this_session_row["query_terms"])
        ]
        assert found
        assert found[0].history_item_ids == []


def test_is_positive_threshold():
    assert is_positive(1.0)  # click
    assert is_positive(2.0)  # cart
    assert is_positive(3.0)  # purchase
    assert not is_positive(0.0)


def test_is_purchase_is_strict_subset_of_is_positive():
    assert is_purchase(3.0)
    assert not is_purchase(1.0)
    assert not is_purchase(2.0)
    assert not is_purchase(0.0)


def test_user_split_groups_reads_user_hash_split_column(tmp_path):
    make_fixture(tmp_path, seed=4)
    tables = load_tables(tmp_path, verify=False)
    groups = user_split_groups(tables.sessions, seed=0)
    n_users = tables.sessions["user_key"].nunique()
    all_split_users = groups["train"] | groups["dev"] | groups["test"]
    assert len(all_split_users) == n_users
    assert not (groups["train"] & groups["dev"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["dev"] & groups["test"])
    assert len(groups["train"]) > 0


def test_item_representation_terms_is_name_terms_only():
    import pandas as pd

    row = pd.Series({"name_terms": [1, 2, 3], "brand_terms": [4], "cate_terms_1": [5]})
    assert item_representation_terms(row) == [1, 2, 3]


def test_item_vocab_terms_includes_brand_and_category():
    import pandas as pd

    row = pd.Series(
        {
            "name_terms": [1, 2],
            "brand_terms": [3],
            "cate_terms_1": [4],
            "cate_terms_2": [],
            "cate_terms_3": [],
            "cate_terms_4": [5],
        }
    )
    assert item_vocab_terms(row) == [1, 2, 3, 4, 5]


def test_torch_dataset_negative_sampling_count(tmp_path):
    make_fixture(tmp_path, seed=6)
    tables = load_tables(tmp_path, verify=False)
    examples = build_examples(tables, history_limit=50)
    item_term_ids = {
        wid: terms for wid, terms in zip(tables.items["wid"], tables.items.apply(item_representation_terms, axis=1))
    }
    ds = JDsearchTorchDataset(
        examples, item_term_ids, tables.term_vocab_size, history_limit=50, num_negatives=5, seed=0
    )
    assert len(ds) > 0
    sample = ds[0]
    assert sample["item_terms"].shape[0] == 6  # 1 positive + 5 negatives
    assert sample["hist_terms"].shape[0] == 50
    assert sample["query_terms"].shape[0] == 32


def test_torch_dataset_get_batch_exact_values():
    """Hand-computed check of get_batch's query/positive-item/history
    padding and masking (the vectorized path's correctness, not just
    its shape) -- one example, one positive candidate.
    """
    item_term_ids = {
        10: [1, 2],       # positive item
        20: [3],          # a history item
        30: [4, 5, 6],    # another history item
        40: [7],          # catalog item never used (negative-sampling pool only)
    }
    examples = [
        Example(
            session_id="s0",
            user_key="u0",
            query_terms=[9, 8],
            history_item_ids=[20, 30],  # most-recent-first, per convention
            candidate_item_ids=[10],
            labels=[1.0],
        )
    ]
    ds = JDsearchTorchDataset(examples, item_term_ids, term_vocab_size=20, history_limit=3, num_negatives=0, seed=0)
    assert len(ds) == 1

    batch = ds.get_batch(np.array([0]))

    # query_terms: [9, 8] followed by zero-padding to 32
    q = batch["query_terms"][0].tolist()
    assert q[:2] == [9, 8]
    assert all(v == 0 for v in q[2:])
    qm = batch["query_mask"][0].tolist()
    assert qm[:2] == [1.0, 1.0]
    assert all(v == 0.0 for v in qm[2:])

    # item_terms: only the positive (num_negatives=0), item 10's terms [1, 2]
    assert batch["item_terms"][0, 0, :2].tolist() == [1, 2]
    assert batch["item_mask"][0, 0, :2].tolist() == [1.0, 1.0]
    assert batch["item_mask"][0, 0, 2:].sum().item() == 0.0

    # history: item 20's terms [3], item 30's terms [4,5,6], then a padding slot (history_limit=3)
    assert batch["hist_terms"][0, 0, :1].tolist() == [3]
    assert batch["hist_terms"][0, 1, :3].tolist() == [4, 5, 6]
    assert batch["hist_valid"][0].tolist() == [1.0, 1.0, 0.0]
    assert batch["hist_mask"][0, 2].sum().item() == 0.0  # the padding history slot is fully masked


# --- parse_numpy_str_list: the real files' stringified-numpy-array encoding ---


def test_parse_numpy_str_list_int_array():
    assert parse_numpy_str_list("[63995226 60257419]", "int") == [63995226, 60257419]


def test_parse_numpy_str_list_float_array():
    assert parse_numpy_str_list("[1. 0. 0.]", "float") == [1.0, 0.0, 0.0]


def test_parse_numpy_str_list_single_element():
    assert parse_numpy_str_list("[42]", "int") == [42]


def test_parse_numpy_str_list_empty_array():
    assert parse_numpy_str_list("[]", "int") == []
    assert parse_numpy_str_list("", "int") == []


def test_parse_numpy_str_list_none_passthrough():
    assert parse_numpy_str_list(None, "int") is None


def test_parse_numpy_str_list_nan_passthrough():
    assert parse_numpy_str_list(float("nan"), "int") is None


def test_parse_numpy_str_list_float_strings_for_int_caster():
    # wid/term-id columns sometimes get stringified from a float numpy
    # array, e.g. "[63995226.]" -- the int caster must still work.
    assert parse_numpy_str_list("[63995226. 60257419.]", "int") == [63995226, 60257419]


def test_parse_numpy_str_list_rejects_truncated_array():
    with pytest.raises(ValueError, match="truncated"):
        parse_numpy_str_list("[1 2 3 ... 998 999 1000]", "int")


def test_parse_numpy_str_list_rejects_missing_brackets():
    with pytest.raises(ValueError):
        parse_numpy_str_list("1 2 3", "int")


def test_parse_numpy_str_list_rejects_unparseable_token():
    with pytest.raises(ValueError):
        parse_numpy_str_list("[1 2 banana]", "int")


def test_parse_numpy_str_list_idempotent_on_list_input():
    assert parse_numpy_str_list([1, 2, 3], "int") == [1, 2, 3]
    assert parse_numpy_str_list([1.0, 2.0], "float") == [1.0, 2.0]


def test_remap_term_ids_shrinks_to_distinct_count_and_is_contiguous(tmp_path):
    make_fixture(tmp_path, seed=3)
    tables = load_tables(tmp_path, verify=False)
    raw_size = tables.term_vocab_size
    remap_term_ids(tables)
    assert tables.term_vocab_size <= raw_size + 1
    # every remapped term id across items/sessions/history must be 1..V
    # (0 is reserved strictly for padding_idx=0)
    seen = set()
    for col in ("name_terms", "brand_terms", "cate_terms_1", "cate_terms_2", "cate_terms_3", "cate_terms_4"):
        for terms in tables.items[col]:
            seen.update(terms or [])
    for terms in tables.sessions["query_terms"]:
        seen.update(terms or [])
    for terms in tables.history["query_terms"]:
        seen.update(terms or [])
    assert min(seen) == 1
    assert 0 not in seen
    assert seen == set(range(1, tables.term_vocab_size))


def test_build_training_examples_from_history_never_touches_sessions(tmp_path):
    make_fixture(tmp_path, seed=4)
    tables = load_tables(tmp_path, verify=False)
    train_examples = build_training_examples_from_history(tables.history, history_limit=50)
    # every training example has exactly one positive candidate (the
    # history-step item), and its session_id is grounded in history.parquet
    assert train_examples
    history_sessions = set(tables.history["session_id"])
    for ex in train_examples:
        assert ex.session_id in history_sessions
        assert len(ex.candidate_item_ids) == 1
        assert ex.labels == [1.0]
    # no leakage: every training target is literally a history.parquet item_wid
    assert_no_test_step_leakage(train_examples, tables.history)


def test_assert_no_test_step_leakage_catches_fabricated_target():
    history = pd.DataFrame(
        [{"session_id": "s0", "event_rank": 0, "item_wid": 111, "query_terms": [1, 2]}]
    )
    fake_example = Example(
        session_id="s0",
        user_key="",
        query_terms=[9],
        history_item_ids=[],
        candidate_item_ids=[999],  # not a real history.parquet item_wid for s0
        labels=[1.0],
    )
    with pytest.raises(AssertionError, match="test-step leakage"):
        assert_no_test_step_leakage([fake_example], history)


def test_build_training_examples_from_history_time_ordering():
    # session with 3 query-bearing steps: step i's context must be
    # exactly the earlier steps, most-recent-first.
    history = pd.DataFrame(
        [
            {"session_id": "s0", "event_rank": 0, "item_wid": 10, "query_terms": [1]},
            {"session_id": "s0", "event_rank": 1, "item_wid": 20, "query_terms": [2]},
            {"session_id": "s0", "event_rank": 2, "item_wid": 30, "query_terms": [3]},
        ]
    )
    examples = build_training_examples_from_history(history, history_limit=50)
    assert len(examples) == 2  # steps 1 and 2 (step 0 has no earlier context)
    assert examples[0].query_terms == [2]
    assert examples[0].candidate_item_ids == [20]
    assert examples[0].history_item_ids == [10]
    assert examples[1].query_terms == [3]
    assert examples[1].candidate_item_ids == [30]
    assert examples[1].history_item_ids == [20, 10]


def test_regression_1indexed_vocab_does_not_freeze_any_real_term_and_w2v_migration(tmp_path):
    """Regression (a): real term ids start at 1 (min_real_term_id == 1) on
    both JDsearch and KuaiSearch so nn.Embedding(..., padding_idx=0) never
    freezes any real term's gradient, and v1->v2 W2V/cache migration asserts
    w2v[0]==0 and w2v[1]!=0.
    """
    import torch
    from whh.baselines.prodsearch.cli import migrate_v1_jd_precompute_cache
    from whh.baselines.prodsearch.kuaisearch_data import TermVocab
    from whh.baselines.prodsearch.model import build_model
    from whh.baselines.prodsearch.train import nce_loss
    from whh.baselines.prodsearch.w2v_init import assert_valid_v2_w2v, migrate_v1_w2v_matrix, train_word2vec

    make_fixture(tmp_path, seed=7)
    tables = load_tables(tmp_path, verify=False)
    remap_term_ids(tables)
    all_jd_terms = {
        t
        for col in ("name_terms", "brand_terms", "cate_terms_1", "cate_terms_2")
        for seq in tables.items[col]
        for t in (seq or [])
    }
    assert min(all_jd_terms) == 1
    assert 0 not in all_jd_terms

    kv = TermVocab(["气炸锅 家用", "蓝牙耳机 降噪"], min_freq=1)
    assert min(kv.word_to_id.values()) == 1
    assert 0 not in kv.word_to_id.values()
    assert kv.vocab_size == len(kv.word_to_id) + 1
    with pytest.raises(AssertionError, match="1-indexed"):
        TermVocab(word_to_id={"bad_zero_term": 0})

    # Verify term_id=1 receives non-zero gradient under padding_idx=0
    model = build_model("zam", vocab_size=tables.term_vocab_size, embedding_size=8)
    batch = {
        "query_terms": torch.tensor([[1, 0, 0, 0]], dtype=torch.long),
        "query_mask": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        "hist_terms": torch.zeros((1, 2, 4), dtype=torch.long),
        "hist_mask": torch.zeros((1, 2, 4)),
        "hist_valid": torch.zeros((1, 2)),
        "item_terms": torch.tensor([[[1, 0, 0, 0], [2, 0, 0, 0]]], dtype=torch.long),
        "item_mask": torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
    }
    loss = nce_loss(model(batch))
    loss.backward()
    grad = model.encoder.term_emb.weight.grad
    assert grad is not None
    assert torch.all(grad[0] == 0.0)
    assert grad[1].abs().sum().item() > 0.0

    # Verify fresh W2V and v1->v2 migrated W2V both have w2v[0]==0, w2v[1]!=0
    fresh_w2v = train_word2vec([[1, 2, 3], [1, 2, 4]], vocab_size=6, dim=8, min_count=1, epochs=1)
    assert_valid_v2_w2v(fresh_w2v, expected_vocab_size=6)
    v1_mat = np.ones((5, 8), dtype=np.float32) * 0.25
    v2_mat = migrate_v1_w2v_matrix(v1_mat)
    assert v2_mat.shape == (6, 8)
    assert np.all(v2_mat[0] == 0.0)
    assert np.any(v2_mat[1] != 0.0)

    # Verify v1->v2 JDsearch precompute migration shifts 0..V-1 -> 1..V
    v1_dummy = {
        "term_vocab_size": 3,
        "items": pd.DataFrame([{"wid": 1, "name_terms": [0, 2], "brand_terms": [], "cate_terms_1": [1]}]),
        "sessions": pd.DataFrame([{"session_id": "s1", "user_key": "u1", "query_terms": [0, 1]}]),
        "history": pd.DataFrame([{"session_id": "s1", "event_rank": 0, "item_wid": 1, "query_terms": [2]}]),
        "examples": [Example("s1", "u1", [0, 1], [], [1], [1.0], row_index=0)],
    }
    v2_migrated = migrate_v1_jd_precompute_cache(v1_dummy)
    assert v2_migrated["term_vocab_size"] == 4
    assert v2_migrated["items"].iloc[0]["name_terms"] == [1, 3]
    assert v2_migrated["examples"][0].query_terms == [1, 2]


def test_regression_out_of_user_uses_train_users_history_without_user_leakage(tmp_path):
    """Regression (c): out_of_user builds training examples from the 80%
    train users' history.parquet (multi-step self-supervised, not 1 row/user
    from sessions.parquet), with train_users & held_users == set() and
    assert_no_test_step_leakage passing, plus exports ranks_oou.parquet.
    """
    from whh.baselines.prodsearch.cli import build_out_of_user_splits, main as jd_main

    make_fixture(tmp_path, seed=11)
    tables = load_tables(tmp_path, verify=False)
    remap_term_ids(tables)
    examples = build_examples(tables, history_limit=50)

    groups = user_split_groups(tables.sessions, seed=0)
    train_users = set(groups["train"])
    held_users = set(groups["dev"]) | set(groups["test"])
    assert (train_users & held_users) == set()

    train_oou, eval_oou = build_out_of_user_splits(
        tables.sessions, tables.history, examples, history_limit=50, seed=0
    )
    n_train_session_rows = sum(1 for ex in examples if ex.user_key in train_users)
    # history.parquet has multiple steps per train session, so history-based
    # training produces strictly more examples than sessions.parquet rows
    assert len(train_oou) > n_train_session_rows

    sid_to_user = dict(zip(tables.sessions["session_id"], tables.sessions["user_key"]))
    train_oou_users = {sid_to_user[ex.session_id] for ex in train_oou}
    eval_oou_users = {ex.user_key for ex in eval_oou}
    assert (train_oou_users & held_users) == set()
    assert (train_oou_users & eval_oou_users) == set()
    assert_no_test_step_leakage(train_oou, tables.history[tables.history["session_id"].map(sid_to_user).isin(train_users)])

    ranks_full = tmp_path / "ranks.parquet"
    ranks_oou = tmp_path / "ranks_oou.parquet"
    report = jd_main(
        [
            "--model", "zam",
            "--data_dir", str(tmp_path),
            "--no_verify_sha256",
            "--eval_mode", "both",
            "--max_steps", "5",
            "--ranks_out", str(ranks_full),
            "--ranks_out_oou", str(ranks_oou),
        ]
    )
    assert ranks_full.exists() and ranks_oou.exists()
    df_oou = pd.read_parquet(ranks_oou)
    assert len(df_oou) == len(eval_oou)
    assert set(df_oou["user_key"]).issubset(held_users)
    assert report["regimes"]["out_of_user"]["train_n_examples"] == len(train_oou)
