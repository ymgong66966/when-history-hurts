import sys
from pathlib import Path


import torch

from whh.baselines.prodsearch.model import ZAM, TEM, build_model


def _toy_batch(batch=3, hist_len=5, n_items=6, term_len=4, vocab=50):
    g = torch.Generator().manual_seed(0)
    return {
        "query_terms": torch.randint(1, vocab, (batch, term_len), generator=g),
        "query_mask": torch.ones(batch, term_len),
        "hist_terms": torch.randint(1, vocab, (batch, hist_len, term_len), generator=g),
        "hist_mask": torch.ones(batch, hist_len, term_len),
        "hist_valid": torch.ones(batch, hist_len),
        "item_terms": torch.randint(1, vocab, (batch, n_items, term_len), generator=g),
        "item_mask": torch.ones(batch, n_items, term_len),
    }


def test_build_model_rejects_unknown_name():
    try:
        build_model("not_a_model", vocab_size=10)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_zam_output_shape():
    model = ZAM(vocab_size=50, embedding_size=16)
    batch = _toy_batch()
    scores = model(batch)
    assert scores.shape == (3, 6)


def test_tem_output_shape():
    model = TEM(vocab_size=50, embedding_size=16, num_heads=2, ff_size=32)
    batch = _toy_batch()
    scores = model(batch)
    assert scores.shape == (3, 6)


def test_zam_zero_attention_when_history_is_empty():
    """With hist_valid all zero (no history at all), ZAM's attention
    must put all weight on the zero vector -- this is the model's
    "not attending to any history" behavior the task spec requires.
    """
    model = ZAM(vocab_size=50, embedding_size=16)
    batch = _toy_batch()
    batch["hist_valid"] = torch.zeros(3, 5)
    model(batch)
    assert torch.allclose(model.last_zero_weight, torch.ones(3), atol=1e-5)


def test_zam_user_representation_equals_zero_vector_when_no_history():
    model = ZAM(vocab_size=50, embedding_size=16)
    query_repr = torch.randn(2, 16)
    hist_repr = torch.randn(2, 5, 16)
    hist_valid = torch.zeros(2, 5)
    user_repr, zero_weight = model.user_representation(query_repr, hist_repr, hist_valid)
    expected = model.zero_vector.unsqueeze(0).expand(2, -1)
    assert torch.allclose(user_repr, expected, atol=1e-5)
    assert torch.allclose(zero_weight, torch.ones(2), atol=1e-5)


def test_tem_handles_all_masked_history_without_nan():
    model = TEM(vocab_size=50, embedding_size=16, num_heads=2, ff_size=32)
    batch = _toy_batch()
    batch["hist_valid"] = torch.zeros(3, 5)
    scores = model(batch)
    assert torch.isfinite(scores).all()


def test_item_query_encoder_masked_mean_ignores_padding():
    from whh.baselines.prodsearch.model import ItemQueryEncoder

    enc = ItemQueryEncoder(vocab_size=10, embedding_size=4)
    terms = torch.tensor([[1, 2, 0, 0]])
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    manual = (enc.term_emb(torch.tensor([1])) + enc.term_emb(torch.tensor([2]))) / 2
    out = enc.encode(terms, mask)
    assert torch.allclose(out, manual, atol=1e-6)
