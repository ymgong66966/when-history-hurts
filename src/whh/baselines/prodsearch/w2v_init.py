"""Skip-gram word2vec pretraining of term-id embeddings, via gensim.

The task spec calls for "word2vec 初始化（term id 上训 word2vec 或随机
初始化+注明）". JDsearch terms are already anonymized integer ids (no
text), so "word2vec" here means: treat each item's term bag (and each
query's term list) as a "sentence" of term ids and train a standard
skip-gram-with-negative-sampling model over those co-occurrences, then
use the resulting input embeddings as the model's initial term
embedding table.

This used to be a from-scratch PyTorch skip-gram (no gensim available
at the time this was first written). That pure-Python implementation
materialized every (center, context) pair into a Python list before
training -- fine on the smoke fixture, but at real JDsearch scale
(hundreds of thousands of sentences) this pair-materialization step
ran for 20+ minutes with zero progress output and no clear ETA. gensim
is now installed instead: its `Word2Vec` is a C (Cython) implementation
that builds pairs/windows internally and parallelizes across workers,
turning this into a minutes-scale step at the same corpus size. Model
architecture and training logic for ZAM/TEM themselves are unchanged;
only this initialization step's implementation changed.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from gensim.models import Word2Vec


def build_sentences(item_term_ids: dict[str, list[int]], query_sentences: list[list[int]]) -> list[list[int]]:
    sentences = [terms for terms in item_term_ids.values() if len(terms) >= 2]
    sentences += [q for q in query_sentences if len(q) >= 2]
    return sentences


class _StrSentences:
    """Re-iterable view over integer term-id sentences yielding `list[str]`
    via a prebuilt `id -> str` lookup table, avoiding a second 12M-16M
    `list[list[str]]` materialization in RAM (~12-20 GiB saved at real scale).
    """

    def __init__(self, sentences, vocab_size: int) -> None:
        self._sentences = sentences
        self._str_table = [str(i) for i in range(max(vocab_size, 1))]

    def __len__(self) -> int:
        return len(self._sentences)

    def __iter__(self):
        table = self._str_table
        n_tab = len(table)
        for sent in self._sentences:
            yield [table[t] if 0 <= t < n_tab else str(t) for t in sent]


def train_word2vec(
    sentences,
    vocab_size: int,
    dim: int = 128,
    window: int = 2,
    num_negatives: int = 5,
    epochs: int = 3,
    lr: float = 0.01,  # unused by gensim's Word2Vec; kept for call-site compatibility
    seed: int = 0,
    workers: int = 4,
    sample_frac: float = 1.0,
    min_count: int = 5,
) -> torch.Tensor:
    """Returns a [vocab_size, dim] float tensor of trained input embeddings.

    Falls back to a plain random-normal init (scaled like the embedding
    layer's default) if there are no usable sentences (e.g. an empty or
    degenerate fixture) -- this path is clearly logged by the caller as
    "random fallback", per the task spec's "注明".

    `sample_frac` < 1.0 runs on a deterministic head-slice of `sentences`
    only -- for the smoke/timing run RL asked for (1% of real sentences)
    before committing to the full corpus. Default 1.0 = full corpus.

    `min_count` and `workers` default to 5 / 4, not gensim's unfiltered
    extreme (min_count=1) or all-CPU (workers=os.cpu_count()): at real
    JDsearch scale (observed: 12,279,627 sentences), `min_count=1` with
    `workers=8` OOMKilled a 48Gi pod -- keeping every singleton term
    (most of them real long-tail term ids, not noise, but enough of them
    to blow up vocab size and the per-worker memory gensim allocates) is
    the likely driver, not the window/negative-sampling hyperparameters.
    `min_count=5` drops the long tail of terms that appear <5 times
    across the whole corpus; those keep this init step's random-normal
    fallback (same "注明" contract the empty-corpus fallback uses), which
    is a reasonable price for a feasible memory footprint. Both are still
    override-able per call site.
    """
    rng = np.random.default_rng(seed)
    out = rng.normal(scale=0.1, size=(vocab_size, dim)).astype(np.float32)
    if vocab_size > 0:
        out[0] = 0.0  # row 0 is strictly reserved for padding_idx=0

    total_len = len(sentences)
    if sample_frac < 1.0:
        n = max(1, int(total_len * sample_frac))
        if isinstance(sentences, list):
            sentences = sentences[:n]
        else:
            from itertools import islice
            sentences = list(islice(sentences, n))
        total_len = len(sentences)

    if total_len == 0:
        return torch.from_numpy(out)

    # gensim's C backend expects str tokens; stream via lookup table rather
    # than materializing 12M-16M list[str] objects in RAM at once.
    str_sentences = _StrSentences(sentences, vocab_size)

    print(
        f"[w2v] building vocab from {len(str_sentences)} sentences "
        f"(min_count={min_count}) ...",
        flush=True,
    )
    model = Word2Vec(
        vector_size=dim,
        window=window,
        sg=1,  # skip-gram, not CBOW
        negative=num_negatives,
        min_count=min_count,
        workers=workers,
        epochs=epochs,
        seed=seed,
    )
    t0 = time.time()
    model.build_vocab(str_sentences)
    print(
        f"[w2v] vocab built in {time.time() - t0:.1f}s: {len(model.wv)} terms "
        f"(min_count={min_count}, out of {vocab_size} possible term ids), "
        f"workers={workers}, sample_frac={sample_frac}.",
        flush=True,
    )
    if len(model.wv) == 0:
        # Every term id was filtered out by min_count (e.g. a tiny/degenerate
        # corpus) -- nothing to train on, fall back to the random init.
        print("[w2v] vocab is empty after min_count filtering; falling back to random init.", flush=True)
        return torch.from_numpy(out)

    t1 = time.time()
    model.train(str_sentences, total_examples=model.corpus_count, epochs=epochs)
    print(f"[w2v] gensim Word2Vec training done in {time.time() - t1:.1f}s.", flush=True)

    hits = 0
    for term_id in range(1, vocab_size):
        key = str(term_id)
        if key in model.wv:
            out[term_id] = model.wv[key]
            hits += 1
    if vocab_size > 0:
        out[0] = 0.0
    print(f"[w2v] filled {hits}/{max(vocab_size - 1, 0)} real term embeddings (row 0 = zeros for padding); rest stay random-init.", flush=True)

    return torch.from_numpy(out)


def migrate_v1_w2v_matrix(w2v_v1: np.ndarray) -> np.ndarray:
    """Deterministically migrate a 0-indexed v1 [V, D] W2V matrix to a
    1-indexed v2 [V+1, D] matrix by prepending an all-zero padding row 0
    and shifting real term i -> i+1.
    """
    if w2v_v1.ndim != 2 or w2v_v1.shape[0] < 1:
        raise ValueError(f"expected 2-D non-empty v1 w2v matrix, got shape={w2v_v1.shape}")
    zero_row = np.zeros((1, w2v_v1.shape[1]), dtype=np.float32)
    w2v_v2 = np.vstack([zero_row, w2v_v1.astype(np.float32, copy=False)])
    assert np.all(w2v_v2[0] == 0.0), "migrated w2v[0] must be all zeros"
    assert np.any(w2v_v2[1] != 0.0), "migrated w2v[1] must be non-zero"
    return w2v_v2


def assert_valid_v2_w2v(emb: torch.Tensor | np.ndarray, expected_vocab_size: int, label: str = "") -> None:
    arr = emb.detach().cpu().numpy() if isinstance(emb, torch.Tensor) else np.asarray(emb)
    if arr.shape[0] != expected_vocab_size:
        raise AssertionError(f"{label}w2v vocab_size mismatch: got {arr.shape[0]}, expected {expected_vocab_size}")
    if not np.all(arr[0] == 0.0):
        raise AssertionError(f"{label}w2v[0] must be all zeros for padding_idx=0, got max_abs={np.max(np.abs(arr[0]))}")
    if expected_vocab_size > 1 and not np.any(arr[1] != 0.0):
        raise AssertionError(f"{label}w2v[1] must be non-zero (real term 1)")
