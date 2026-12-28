import sys
from pathlib import Path


from whh.baselines.prodsearch.schema import (
    LABEL_SCALE,
    RELEASE_SPLIT_COLUMN,
    RELEASE_SPLIT_TEST_VALUE,
    REQUIRED_COLUMNS,
    STRINGIFIED_LIST_COLUMNS,
    USER_SPLIT_COLUMN,
)


def test_label_scale_is_confirmed_click_cart_purchase():
    assert LABEL_SCALE == {"none": 0.0, "click": 1.0, "cart": 2.0, "purchase": 3.0}


def test_required_columns_cover_all_three_tables():
    assert set(REQUIRED_COLUMNS) == {"sessions", "history", "items"}
    assert "candidates" in REQUIRED_COLUMNS["sessions"]
    assert "candidate_labels" in REQUIRED_COLUMNS["sessions"]
    assert USER_SPLIT_COLUMN in REQUIRED_COLUMNS["sessions"]
    assert RELEASE_SPLIT_COLUMN in REQUIRED_COLUMNS["sessions"]
    assert "item_wid" in REQUIRED_COLUMNS["history"]
    assert "wid" in REQUIRED_COLUMNS["items"]
    assert "name_terms" in REQUIRED_COLUMNS["items"]


def test_release_split_test_value_is_test():
    assert RELEASE_SPLIT_TEST_VALUE == "test"


def test_stringified_list_columns_cover_every_list_valued_field():
    assert STRINGIFIED_LIST_COLUMNS["sessions"] == {
        "query_terms": "int",
        "candidates": "int",
        "candidate_labels": "float",
    }
    assert STRINGIFIED_LIST_COLUMNS["history"] == {"query_terms": "int"}
    assert set(STRINGIFIED_LIST_COLUMNS["items"]) == {
        "name_terms",
        "brand_terms",
        "cate_terms_1",
        "cate_terms_2",
        "cate_terms_3",
        "cate_terms_4",
    }
