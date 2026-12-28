"""Low-level parsers for JDsearch raw text fields.

Field separators per the JDsearch README:
- list fields (names ending in "_list") are joined with "_"
- term-id sequences (query, history_qry_list, name, brand_name,
  cate_name_1..4) are joined with "\x18" (octal \030, shown as ^X in vim)
- history_qry_list entries use the literal token "-1" for a query-less
  behavior
"""
from __future__ import annotations

TERM_SEP = "\x18"
LIST_SEP = "_"

HISTORY_TYPE_MAP = {
    "ORD": "purchase",
    "CLICK": "click",
    "CART": "cart",
    "FLW": "follow",
}


def split_list(raw: str, sep: str = LIST_SEP) -> list[str]:
    """Split a '_'-joined list field. Empty string means an empty list."""
    if raw == "":
        return []
    return raw.split(sep)


def parse_term_seq(raw: str) -> list[int]:
    """Parse a single '\x18'-joined term-id sequence into ints.

    Empty inner tokens (an empty raw string, or a doubled/leading/trailing
    separator) are dropped rather than raising: the full dataset contains
    these even though the tiny GitHub sample does not.
    """
    if raw == "" or raw == "-1":
        return []
    return [int(t) for t in raw.split(TERM_SEP) if t != ""]


def parse_term_seq_or_none(raw: str) -> list[int] | None:
    """Like parse_term_seq, but '' or '-1' (query-less behavior) map to None."""
    if raw == "" or raw == "-1":
        return None
    return [int(t) for t in raw.split(TERM_SEP) if t != ""]


def parse_int_list(raw: str) -> list[int]:
    return [int(x) for x in split_list(raw)]


def parse_float_list(raw: str) -> list[float]:
    return [float(x) for x in split_list(raw)]


def parse_history_qry_list(raw: str) -> list[list[int] | None]:
    return [parse_term_seq_or_none(tok) for tok in split_list(raw)]


def parse_history_type_list(raw: str) -> list[str]:
    return [HISTORY_TYPE_MAP[tok] for tok in split_list(raw)]


class BehaviorRow:
    """Parsed fields of one line of user_behavior_data.txt."""

    __slots__ = (
        "query_terms",
        "candidate_wids",
        "candidate_labels",
        "history_qry",
        "history_wids",
        "history_types",
        "history_time",
    )

    def __init__(self, line: str):
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 7:
            raise ValueError(f"expected 7 tab-separated fields, got {len(parts)}")
        (
            query,
            candidate_wid_list,
            candidate_label_list,
            history_qry_list,
            history_wid_list,
            history_type_list,
            history_time_list,
        ) = parts

        self.query_terms = parse_term_seq(query)
        self.candidate_wids = parse_int_list(candidate_wid_list)
        self.candidate_labels = parse_float_list(candidate_label_list)
        self.history_qry = parse_history_qry_list(history_qry_list)
        self.history_wids = parse_int_list(history_wid_list)
        self.history_types = parse_history_type_list(history_type_list)
        self.history_time = parse_int_list(history_time_list)

        n = len(self.history_wids)
        if len(self.history_qry) != n or len(self.history_types) != n:
            raise ValueError(
                "history_qry_list/history_wid_list/history_type_list length mismatch: "
                f"{len(self.history_qry)}, {n}, {len(self.history_types)}"
            )
        if len(self.history_time) != n + 1:
            raise ValueError(
                f"history_time_list must be one longer than history_wid_list "
                f"(got {len(self.history_time)} vs {n})"
            )
        if len(self.candidate_wids) != len(self.candidate_labels):
            raise ValueError("candidate_wid_list/candidate_label_list length mismatch")


class ItemRow:
    """Parsed fields of one line of product_meta_data.txt."""

    __slots__ = (
        "wid",
        "name_terms",
        "brand_id",
        "brand_terms",
        "cate_id",
        "cate_terms",
        "shop_id",
    )

    def __init__(self, line: str):
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 13:
            raise ValueError(f"expected 13 tab-separated fields, got {len(parts)}")
        (
            wid,
            name,
            brand_id,
            brand_name,
            cate_id_1,
            cate_name_1,
            cate_id_2,
            cate_name_2,
            cate_id_3,
            cate_name_3,
            cate_id_4,
            cate_name_4,
            shop_id,
        ) = parts

        self.wid = int(wid)
        self.name_terms = parse_term_seq(name)
        self.brand_id = int(brand_id)
        self.brand_terms = parse_term_seq(brand_name)
        self.cate_id = [int(cate_id_1), int(cate_id_2), int(cate_id_3), int(cate_id_4)]
        self.cate_terms = [
            parse_term_seq(cate_name_1),
            parse_term_seq(cate_name_2),
            parse_term_seq(cate_name_3),
            parse_term_seq(cate_name_4),
        ]
        self.shop_id = int(shop_id)
