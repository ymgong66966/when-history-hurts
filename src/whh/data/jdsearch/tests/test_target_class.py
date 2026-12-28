import unittest

from whh.data.jdsearch.target_class import classify_session, resolve_category


class TestResolveCategory(unittest.TestCase):
    def test_missing_wid_is_none(self):
        self.assertIsNone(resolve_category({}, 1))

    def test_uses_cate_id_3_when_present(self):
        self.assertEqual(resolve_category({1: (30, 20)}, 1), 30)

    def test_falls_back_to_cate_id_2_when_cate_id_3_is_zero(self):
        self.assertEqual(resolve_category({1: (0, 20)}, 1), 20)


class TestClassifySession(unittest.TestCase):
    ITEMS = {
        100: (30, 20),  # repurchased item, category 30
        200: (30, 20),  # same category as 100, different wid
        300: (40, 20),  # different category entirely
        400: (99, 0),  # clicked item's category
        999: None,  # intentionally absent from ITEMS below
    }

    def setUp(self):
        self.items = {k: v for k, v in self.ITEMS.items() if v is not None}

    def test_no_history(self):
        classes, cart, follow = classify_session([100], [], [], self.items)
        self.assertEqual(classes, ["no_history"])
        self.assertEqual(cart, [False])
        self.assertEqual(follow, [False])

    def test_repurchase_by_wid(self):
        classes, _, _ = classify_session(
            [100], ["purchase"], [100], self.items
        )
        self.assertEqual(classes, ["repurchase"])

    def test_reclick_by_wid(self):
        classes, _, _ = classify_session([400], ["click"], [400], self.items)
        self.assertEqual(classes, ["reclick"])

    def test_new_in_bought_category(self):
        classes, _, _ = classify_session(
            [200], ["purchase"], [100], self.items
        )
        self.assertEqual(classes, ["new_in_bought_category"])

    def test_new_in_clicked_category_not_bought(self):
        classes, _, _ = classify_session(
            [401], ["click"], [400], {**self.items, 401: (99, 0)}
        )
        self.assertEqual(classes, ["new_in_clicked_category"])

    def test_new_category(self):
        classes, _, _ = classify_session(
            [500], ["purchase"], [100], {**self.items, 500: (77, 77)}
        )
        self.assertEqual(classes, ["new_category"])

    def test_unknown_category_when_target_meta_missing(self):
        classes, _, _ = classify_session([999], ["purchase"], [100], self.items)
        self.assertEqual(classes, ["unknown_category"])

    def test_cart_and_follow_tracked_separately_from_target_class(self):
        classes, cart, follow = classify_session(
            [500],
            ["purchase", "cart", "follow"],
            [100, 500, 500],
            {**self.items, 500: (77, 77)},
        )
        self.assertEqual(classes, ["new_category"])
        self.assertEqual(cart, [True])
        self.assertEqual(follow, [True])


if __name__ == "__main__":
    unittest.main()
