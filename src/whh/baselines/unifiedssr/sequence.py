"""Turns JDsearch `Example`s (data.py) into the per-sample record shape
the vendored `batch.py` collate functions expect: a dict with keys
`uid`, `pid_list`, `qry_list` (UnifiedSSR) or `qry_ids` (UnifiedSSR+),
`length`, `flag='search'`.

**Adaptation, not an upstream-documented format** (ARMS.md section 1,
flagged `possible`): neither upstream repo ships the script that built
its own `pretrain_search.pkl`/`finetune_search.pkl`/`test_search.pkl`
files (both READMEs point at a pre-built Google Drive download instead,
see `vendor/unifiedssr/README.md`'s "Datasets" section) -- so this
module's job is to build an equivalent in-memory record list from
JDsearch build/v1 that is faithful to what `model.py`'s `forward()` for
the 'search' task actually consumes, read directly off the vendored
source:

- `pid_list[i]` / `qry_list[i]` (or `qry_ids[i]`) is "the product the
  user ultimately interacted with for query i" and "that query", in
  chronological order. `model.forward` feeds `pids_in` (the whole
  sequence, teacher-forced) through a shared encoder alongside the
  parallel query sequence, and `next_product_search` reads out the
  *last* position to score the next product -- see
  `vendor/*/model.py:forward`'s `else: # task == 'search'` branch and
  `batch.py`'s `collate_test`/`collate_val` (`pid_last_idx = length -
  2`, i.e. second-to-last position, with the *last* list element held
  out as `pid_tgt`).
- This baseline treats **each JDsearch session independently** as one
  short sequence: `pid_list` = that session's query-bearing history
  items (oldest first, already capped at `history_limit` by
  `data.build_examples`) followed by the session's own positive
  candidate item (`data.session_positive_item`); `qry_list`/`qry_ids`
  is the aligned query at each of those same steps (each history item's
  *own* `query_terms` from `history.parquet`, then the session's
  current `query_terms` for the final step). This loses the
  cross-session continuity the upstream papers' user logs likely have
  (JDsearch build/v1 has no cross-session timestamp to join on --
  confirmed in `baselines/prodsearch`'s schema work) -- open item for
  the coordinator, see ARMS.md section 1.
- A session with fewer than 2 steps (i.e. no query-bearing history at
  all) cannot form a "predict the last from the rest" example and is
  dropped (`min_length=2` below): `collate_test`/`collate_val` need
  `pid_list[:-1]` to be non-empty.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .data import Example, session_positive_item


def remap_user_ids(examples: list[Example]) -> tuple[list[Example], dict]:
    """UnifiedSSR's `u_embed` indexes users by `int(data['uid'])`
    (`vendor/*/batch.py`), so JDsearch's `user_key` (str/int, schema.py)
    must become a dense 0..N-1 int id. Returns (remapped examples,
    {original_user_key: new_int_id}).
    """
    id_map: dict = {}
    remapped = []
    for ex in examples:
        if ex.user_key not in id_map:
            id_map[ex.user_key] = len(id_map)
        remapped.append(replace(ex, user_key=id_map[ex.user_key]))
    return remapped, id_map


def remap_item_ids(examples: list[Example]) -> tuple[list[Example], dict]:
    """`product_vocab_size`'s `max(wid) + 1` convention silently assumed
    `item_wid` was already a dense 0..N-1 id. On real data it is a raw,
    sparse catalog id (schema.py: e.g. `63995226`), so that convention
    sized `p_embed` by the *raw id range* instead of the actual number
    of distinct items -- an Embedding(~tens of millions, emb_size) that
    blew past the L4's 22GB during `model.to(device)` (ARMS.md). This
    builds a dense 1..N remap (0 stays reserved for padding, matching
    `remap_user_ids` and the vendored `padding_value` convention) over
    every item id in any example's history or candidates, and rewrites
    both fields through it. Returns (remapped examples, {raw_wid: dense_id}).

    Must run over ALL examples (train+eval combined) before computing
    `product_vocab_size` or building any records, same as
    `remap_user_ids` -- an eval-only item must still get a dense id.
    """
    id_map: dict = {}

    def get_id(wid: int) -> int:
        if wid not in id_map:
            id_map[wid] = len(id_map) + 1  # 0 reserved for padding
        return id_map[wid]

    remapped = [
        replace(
            ex,
            history_item_ids=[get_id(w) for w in ex.history_item_ids],
            candidate_item_ids=[get_id(w) for w in ex.candidate_item_ids],
        )
        for ex in examples
    ]
    return remapped, id_map


def remap_term_ids(examples: list[Example]) -> tuple[list[Example], dict]:
    """Same sparse-raw-id risk as `remap_item_ids`, for query term ids
    (schema.py: "anonymized term ids", not confirmed dense) -- fixes
    `term_vocab_size`'s `max(term) + 1` the same way. Returns
    (remapped examples, {raw_term_id: dense_id}).
    """
    id_map: dict = {}

    def get_id(term: int) -> int:
        if term not in id_map:
            id_map[term] = len(id_map) + 1  # 0 reserved for padding
        return id_map[term]

    remapped = [
        replace(
            ex,
            query_terms=[get_id(t) for t in ex.query_terms],
            history_query_terms=[[get_id(t) for t in q] for q in ex.history_query_terms],
        )
        for ex in examples
    ]
    return remapped, id_map


def build_search_records(
    examples: list[Example],
    min_length: int = 2,
) -> list[dict]:
    """UnifiedSSR record shape: `qry_list[i]` is a list of term ids.

    **Eval-only.** Appends the session's own held-out positive
    candidate (`session_positive_item`, from sessions.parquet's
    `candidates`/`candidate_labels`) as the final `pid_list`/`qry_list`
    step, which is exactly what Protocol A/B's eval needs: the thing
    being scored. Do NOT feed this to training (`train_model`'s
    `collate_pretrain` reserves `pid_list`'s last element as the
    training target) -- doing so literally trains the model to predict
    its own eval label for that session (confirmed leak, 2026-12-22:
    ussrb-ussrplus's MRR climbed monotonically past the published
    0.2672 because of exactly this, not real learning). Use
    `build_pretrain_records` for training instead.
    """
    records = []
    for ex in examples:
        pos_item = session_positive_item(ex)
        if pos_item is None:
            continue
        pid_list = list(ex.history_item_ids) + [pos_item]
        qry_list = list(ex.history_query_terms) + [list(ex.query_terms)]
        if len(pid_list) < min_length:
            continue
        records.append(
            {
                "uid": ex.user_key,
                "pid_list": pid_list,
                "qry_list": qry_list,
                "length": len(pid_list),
                "flag": "search",
                "session_id": ex.session_id,  # not read by vendored batch.py; carried for our own eval bookkeeping
            }
        )
    return records


def build_pretrain_records(
    examples: list[Example],
    min_length: int = 2,
) -> list[dict]:
    """Training-only record builder: `pid_list`/`qry_list` are each
    session's own query-bearing history ONLY (`history_item_ids`/
    `history_query_terms`, both from history.parquet, h_1..h_T in
    chronological order) -- never `query_terms`/`candidate_item_ids`/
    `labels` (all from sessions.parquet, i.e. that session's own
    held-out test step). `train_model`'s `collate_pretrain` reserves
    `pid_list`'s last element (h_T, still strictly earlier than the
    test step) as the training target, so this predicts h_T from
    h_1..h_{T-1} -- ordinary next-item prediction confined to history
    that happened before the query being evaluated, with no path to
    the eval label at all (unlike `build_search_records`, see its
    docstring for the leak this replaces). `min_length=2` means >=2
    history steps, i.e. >=1 to predict from.
    """
    records = []
    for ex in examples:
        pid_list = list(ex.history_item_ids)
        if len(pid_list) < min_length:
            continue
        records.append(
            {
                "uid": ex.user_key,
                "pid_list": pid_list,
                "qry_list": list(ex.history_query_terms),
                "length": len(pid_list),
                "flag": "search",
                "session_id": ex.session_id,
            }
        )
    return records


@dataclass
class QueryVocab:
    """Deduplicates `query_terms` tuples into small integer ids for
    UnifiedSSR+'s `qry_ids` (its `q_embed` is a lookup table over
    `args.query_vocab` distinct queries, not an average over term
    embeddings -- see `vendor/unifiedssr_plus/VENDOR.md`). id 0 is
    reserved as the padding id (`args.padding_value`, confirmed from
    both vendored parsers).
    """

    term_tuple_to_id: dict[tuple[int, ...], int]

    @property
    def size(self) -> int:
        return len(self.term_tuple_to_id) + 1  # +1 for the padding id 0

    def id_for(self, query_terms: list[int]) -> int:
        key = tuple(query_terms)
        if key not in self.term_tuple_to_id:
            self.term_tuple_to_id[key] = len(self.term_tuple_to_id) + 1
        return self.term_tuple_to_id[key]


def build_query_vocab(examples: list[Example]) -> QueryVocab:
    vocab = QueryVocab(term_tuple_to_id={})
    for ex in examples:
        for q in ex.history_query_terms:
            vocab.id_for(q)
        vocab.id_for(ex.query_terms)
    return vocab


def build_search_records_plus(
    examples: list[Example],
    query_vocab: QueryVocab,
    min_length: int = 2,
) -> list[dict]:
    """UnifiedSSR+ record shape: `qry_ids[i]` is a single integer query id.

    **Eval-only** -- same reason as `build_search_records`'s docstring:
    appends the session's own held-out positive candidate, which must
    never be fed to training. Use `build_pretrain_records_plus` instead.
    """
    records = []
    for ex in examples:
        pos_item = session_positive_item(ex)
        if pos_item is None:
            continue
        pid_list = list(ex.history_item_ids) + [pos_item]
        qry_ids = [query_vocab.id_for(q) for q in ex.history_query_terms] + [query_vocab.id_for(ex.query_terms)]
        if len(pid_list) < min_length:
            continue
        records.append(
            {
                "uid": ex.user_key,
                "pid_list": pid_list,
                "qry_ids": qry_ids,
                "length": len(pid_list),
                "flag": "search",
                "session_id": ex.session_id,
            }
        )
    return records


def build_pretrain_records_plus(
    examples: list[Example],
    query_vocab: QueryVocab,
    min_length: int = 2,
) -> list[dict]:
    """Training-only record builder for UnifiedSSR+, same h_1..h_T
    history-only construction as `build_pretrain_records` (see its
    docstring for why) -- `qry_ids[i]` is a single integer query id
    (`query_vocab.id_for`) instead of a term-id list.
    """
    records = []
    for ex in examples:
        pid_list = list(ex.history_item_ids)
        if len(pid_list) < min_length:
            continue
        records.append(
            {
                "uid": ex.user_key,
                "pid_list": pid_list,
                "qry_ids": [query_vocab.id_for(q) for q in ex.history_query_terms],
                "length": len(pid_list),
                "flag": "search",
                "session_id": ex.session_id,
            }
        )
    return records


def product_vocab_size(examples: list[Example]) -> int:
    """max wid across history + candidates, +1 (vendored code 0-indexes
    with 0 reserved for padding; ARMS.md section 4 confirms `product_vocab
    = max_wid + 1` matches both vendored `utils/parser.py`'s convention
    for `args.product_vocab`).
    """
    max_wid = 0
    for ex in examples:
        for item_id in ex.history_item_ids:
            max_wid = max(max_wid, item_id)
        for item_id in ex.candidate_item_ids:
            max_wid = max(max_wid, item_id)
    return max_wid + 1


def term_vocab_size(examples: list[Example]) -> int:
    """max term id across query_terms (current + history), +1."""
    max_term = 0
    for ex in examples:
        for t in ex.query_terms:
            max_term = max(max_term, t)
        for q in ex.history_query_terms:
            for t in q:
                max_term = max(max_term, t)
    return max_term + 1


def user_vocab_size(examples: list[Example]) -> int:
    """UnifiedSSR's `u_embed` is indexed by `int(data['uid'])` (see
    `vendor/*/batch.py`'s `uids = [int(data['uid']) for data in
    batch_data]`) -- JDsearch's `user_key` must therefore be an integer
    id for this baseline, not an opaque string. `harness.py` builds a
    dense 1..N remapping (`UserIdMap`) before calling this; this
    function assumes that remapping has already been applied, i.e.
    `ex.user_key` is already a small non-negative int.
    """
    max_uid = 0
    for ex in examples:
        max_uid = max(max_uid, int(ex.user_key))
    return max_uid + 1
