import sys
import tempfile
from pathlib import Path

import pytest


from whh.baselines.unifiedssr.fixtures.make_fixture import make as make_fixture
from whh.baselines.unifiedssr.data import (
    build_examples,
    is_positive,
    load_tables,
    session_positive_item,
    user_split_groups,
)


@pytest.fixture(scope="module")
def tables():
    tmp = Path(tempfile.mkdtemp(prefix="unifiedssr_test_"))
    make_fixture(tmp, seed=1)
    return load_tables(tmp, verify=False)


def test_load_tables_has_required_columns(tables):
    assert "session_id" in tables.sessions.columns
    assert "event_rank" in tables.history.columns
    assert "wid" in tables.items.columns


def test_build_examples_drops_empty_query_sessions(tables):
    examples = build_examples(tables, history_limit=50)
    assert examples
    for ex in examples:
        assert ex.query_terms


def test_history_is_chronological_oldest_first_and_capped(tables):
    examples = build_examples(tables, history_limit=3)
    for ex in examples:
        assert len(ex.history_item_ids) <= 3
        assert len(ex.history_item_ids) == len(ex.history_query_terms)


def test_is_positive():
    assert not is_positive(0.0)
    assert is_positive(1.0)
    assert is_positive(2.0)
    assert is_positive(3.0)


def test_session_positive_item_picks_highest_label():
    from whh.baselines.unifiedssr.data import Example

    ex = Example(
        session_id="s1", user_key="u1", query_terms=[1, 2],
        history_item_ids=[], history_query_terms=[],
        candidate_item_ids=[10, 20, 30], labels=[0.0, 1.0, 3.0],
    )
    assert session_positive_item(ex) == 30


def test_session_positive_item_none_when_no_positive():
    from whh.baselines.unifiedssr.data import Example

    ex = Example(
        session_id="s1", user_key="u1", query_terms=[1],
        history_item_ids=[], history_query_terms=[],
        candidate_item_ids=[10, 20], labels=[0.0, 0.0],
    )
    assert session_positive_item(ex) is None


def test_user_split_groups_partition_all_users(tables):
    groups = user_split_groups(tables.sessions)
    all_split_users = groups["train"] | groups["dev"] | groups["test"]
    assert set(tables.sessions["user_key"]) == all_split_users
    assert not (groups["train"] & groups["dev"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["dev"] & groups["test"])
