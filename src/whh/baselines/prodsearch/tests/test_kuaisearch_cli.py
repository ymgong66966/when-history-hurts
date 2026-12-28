import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


from whh.baselines.prodsearch.kuaisearch_cli import main as kuaisearch_main


def test_smoke_end_to_end(tmp_path):
    report = kuaisearch_main(
        [
            "--model", "zam",
            "--smoke",
            "--cache_local", str(tmp_path / "cache.pkl"),
            "--ranks_out", str(tmp_path / "ranks.parquet"),
        ]
    )
    assert report["model"] == "zam"
    assert report["dataset"] == "kuaisearch"
    assert report["smoke"] is True
    assert report["train_n_examples"] > 0
    ranks_df = pd.read_parquet(tmp_path / "ranks.parquet")
    assert set(ranks_df.columns) == {"session_id", "user_key", "best_positive_rank", "missing"}
    assert len(ranks_df) > 0


def test_smoke_second_model_reuses_precompute_and_w2v_cache(tmp_path):
    cache_local = tmp_path / "cache.pkl"
    kuaisearch_main(["--model", "zam", "--smoke", "--cache_local", str(cache_local)])
    assert cache_local.exists()
    w2v_caches = list(tmp_path.glob("kuai_w2v_*.npy"))
    assert w2v_caches, "expected a w2v matrix cache file to be written"

    # second model: cache hit should skip load_kuaisearch_tables/build_vocab
    # and gensim training entirely (both print a "loading cached ..." line).
    result = subprocess.run(
        [
            sys.executable, "-u", "-m", "prodsearch.kuaisearch_cli",
            "--model", "tem", "--smoke", "--cache_local", str(cache_local),
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "loading precompute cache from local" in result.stdout + result.stderr
    assert "loading cached w2v matrix from" in result.stdout + result.stderr


def test_train_positives_purchase_only_drops_click_labels(tmp_path):
    from whh.baselines.prodsearch.fixtures.make_kuaisearch_fixture import make as make_fixture
    from whh.baselines.prodsearch.kuaisearch_data import build_train_examples, build_vocab, load_kuaisearch_tables

    make_fixture(tmp_path, seed=0)
    tables = load_kuaisearch_tables(tmp_path)
    vocab = build_vocab(tables, min_freq=1)

    both = build_train_examples(tables, vocab, history_limit=10, train_positives="purchase_and_click")
    purchase_only = build_train_examples(tables, vocab, history_limit=10, train_positives="purchase_only")

    both_click_labels = sum(1 for ex in both for l in ex.labels if l == 1.0)
    purchase_only_click_labels = sum(1 for ex in purchase_only for l in ex.labels if l == 1.0)
    assert both_click_labels > 0
    assert purchase_only_click_labels == 0
