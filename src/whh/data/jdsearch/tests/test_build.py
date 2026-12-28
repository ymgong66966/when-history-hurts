import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from whh.data.jdsearch.build import run
from whh import config as whh_config

SAMPLE_DIR = Path(
    str(whh_config.data_path("jdsearch", "samples"))
)


@unittest.skipUnless(SAMPLE_DIR.exists(), "JDsearch sample files not downloaded")
class TestBuildOnSample(unittest.TestCase):
    def test_builds_three_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            stats = run(SAMPLE_DIR, out)

            self.assertGreater(stats["sessions_rows"], 0)
            self.assertGreater(stats["history_rows"], 0)
            self.assertGreater(stats["items_rows"], 0)

            sessions = pq.read_table(out / "sessions.parquet")
            history = pq.read_table(out / "history.parquet")
            items = pq.read_table(out / "items.parquet")

            self.assertEqual(sessions.num_rows, stats["sessions_rows"])
            self.assertEqual(history.num_rows, stats["history_rows"])
            self.assertEqual(items.num_rows, stats["items_rows"])

            # every history row references a session that exists
            session_ids = set(sessions.column("session_id").to_pylist())
            self.assertTrue(
                set(history.column("session_id").to_pylist()).issubset(session_ids)
            )

            # target_class (and the cart/follow flags) are aligned 1:1 with
            # purchased, not with has_purchase/candidates
            purchased = sessions.column("purchased").to_pylist()
            target_class = sessions.column("target_class").to_pylist()
            cart_flags = sessions.column("history_cart_same_wid").to_pylist()
            follow_flags = sessions.column("history_follow_same_wid").to_pylist()
            for p, tc, cf, ff in zip(purchased, target_class, cart_flags, follow_flags):
                self.assertEqual(len(p), len(tc))
                self.assertEqual(len(p), len(cf))
                self.assertEqual(len(p), len(ff))

            valid_classes = {
                "no_history",
                "repurchase",
                "reclick",
                "unknown_category",
                "new_in_bought_category",
                "new_in_clicked_category",
                "new_category",
            }
            for row in target_class:
                for c in row:
                    self.assertIn(c, valid_classes)


if __name__ == "__main__":
    unittest.main()
