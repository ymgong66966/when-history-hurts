import sys
from pathlib import Path


import torch

from whh.baselines.prodsearch.w2v_init import build_sentences, train_word2vec


def test_build_sentences_filters_short_sequences():
    items = {"i1": [1, 2, 3], "i2": [4], "i3": []}
    queries = [[5, 6], [7]]
    sentences = build_sentences(items, queries)
    assert [1, 2, 3] in sentences
    assert [5, 6] in sentences
    assert [4] not in sentences  # too short
    assert [7] not in sentences


def test_train_word2vec_returns_correct_shape():
    sentences = [[1, 2, 3, 4], [2, 3, 1], [5, 6, 7, 5, 6]]
    emb = train_word2vec(sentences, vocab_size=10, dim=8, epochs=1)
    assert emb.shape == (10, 8)
    assert torch.isfinite(emb).all()


def test_train_word2vec_falls_back_to_random_init_when_no_sentences():
    emb = train_word2vec([], vocab_size=10, dim=8)
    assert emb.shape == (10, 8)
    assert torch.isfinite(emb).all()
