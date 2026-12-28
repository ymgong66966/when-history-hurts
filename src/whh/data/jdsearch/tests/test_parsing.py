import unittest

from whh.data.jdsearch.parsing import (
    BehaviorRow,
    ItemRow,
    parse_float_list,
    parse_history_qry_list,
    parse_history_type_list,
    parse_int_list,
    parse_term_seq,
)


class TestPrimitives(unittest.TestCase):
    def test_parse_term_seq_splits_on_0x18(self):
        self.assertEqual(parse_term_seq("12\x1832\x1856"), [12, 32, 56])

    def test_parse_term_seq_single_term(self):
        self.assertEqual(parse_term_seq("456"), [456])

    def test_parse_term_seq_empty(self):
        self.assertEqual(parse_term_seq(""), [])

    def test_parse_int_list_splits_on_underscore(self):
        self.assertEqual(parse_int_list("456_457_789"), [456, 457, 789])

    def test_parse_int_list_empty(self):
        self.assertEqual(parse_int_list(""), [])

    def test_parse_float_list(self):
        self.assertEqual(parse_float_list("3.0_0.0_0.0"), [3.0, 0.0, 0.0])

    def test_parse_history_type_list_maps_codes(self):
        self.assertEqual(
            parse_history_type_list("ORD_CLICK_CART"),
            ["purchase", "click", "cart"],
        )

    def test_parse_history_qry_list_handles_minus_one_as_none(self):
        parsed = parse_history_qry_list("323\x18328\x18196_-1_12\x1854")
        self.assertEqual(parsed, [[323, 328, 196], None, [12, 54]])

    def test_parse_history_qry_list_handles_empty_token_as_none(self):
        # Full dataset has query-less tokens encoded as an empty string
        # between underscores, not just the literal "-1" seen in the
        # GitHub sample.
        parsed = parse_history_qry_list("323\x18328__12\x1854")
        self.assertEqual(parsed, [[323, 328], None, [12, 54]])

    def test_parse_term_seq_drops_empty_inner_tokens(self):
        # A doubled/leading/trailing \x18 separator shouldn't crash int().
        self.assertEqual(parse_term_seq("12\x18\x1856"), [12, 56])


class TestBehaviorRow(unittest.TestCase):
    """The README's own worked example."""

    LINE = (
        "12\x1832\x1856\t456_457_789\t3.0_0.0_0.0\t"
        "323\x18328\x18196_-1_12\x1854\t889_256_345\tORD_CLICK_CART\t0_12_4_5"
    )

    def test_fields(self):
        row = BehaviorRow(self.LINE)
        self.assertEqual(row.query_terms, [12, 32, 56])
        self.assertEqual(row.candidate_wids, [456, 457, 789])
        self.assertEqual(row.candidate_labels, [3.0, 0.0, 0.0])
        self.assertEqual(row.history_qry, [[323, 328, 196], None, [12, 54]])
        self.assertEqual(row.history_wids, [889, 256, 345])
        self.assertEqual(row.history_types, ["purchase", "click", "cart"])
        self.assertEqual(row.history_time, [0, 12, 4, 5])

    def test_history_time_is_one_longer_than_history_wids(self):
        row = BehaviorRow(self.LINE)
        self.assertEqual(len(row.history_time), len(row.history_wids) + 1)

    def test_rejects_mismatched_history_time_length(self):
        bad = self.LINE.rsplit("\t", 1)[0] + "\t0_12_4"
        with self.assertRaises(ValueError):
            BehaviorRow(bad)

    def test_no_history_user(self):
        line = "12\t456\t0.0\t\t\t\t0"
        row = BehaviorRow(line)
        self.assertEqual(row.history_wids, [])
        self.assertEqual(row.history_qry, [])
        self.assertEqual(row.history_types, [])
        self.assertEqual(row.history_time, [0])


class TestItemRow(unittest.TestCase):
    LINE = (
        "9227588\t64817571\x1860257419\t81333812\t64817571\x1841787705\t"
        "63959387\t223100\t98427937\t29891364\x1852614330\t"
        "87842331\t6942514\x1833857956\t26397670\t6942514\x1833857956\t76923113"
    )

    def test_fields(self):
        row = ItemRow(self.LINE)
        self.assertEqual(row.wid, 9227588)
        self.assertEqual(row.name_terms, [64817571, 60257419])
        self.assertEqual(row.brand_id, 81333812)
        self.assertEqual(row.brand_terms, [64817571, 41787705])
        self.assertEqual(row.cate_id, [63959387, 98427937, 87842331, 26397670])
        self.assertEqual(row.cate_terms[1], [29891364, 52614330])
        self.assertEqual(row.shop_id, 76923113)


if __name__ == "__main__":
    unittest.main()
