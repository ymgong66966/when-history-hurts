import tempfile
import unittest
from pathlib import Path

from whh.data.jdsearch.build import run
from whh.data.jdsearch.report import build_summary
from whh import config as whh_config

SAMPLE_DIR = whh_config.data_path("jdsearch", "samples")


@unittest.skipUnless(SAMPLE_DIR.exists(), "JDsearch sample files not downloaded")
class TestReport(unittest.TestCase):
    def test_summary_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run(SAMPLE_DIR, out)
            summary = build_summary(out)

            self.assertEqual(summary["row_counts"]["sessions"], 3)
            self.assertEqual(summary["row_counts"]["history"], 230)
            self.assertEqual(summary["row_counts"]["items"], 409)
            self.assertIn("test", summary["target_class_distribution_by_release_split"])
            self.assertIn("missing_meta_wids", summary)
            self.assertGreaterEqual(
                summary["missing_meta_wids"]["distinct_missing_wids"], 0
            )


if __name__ == "__main__":
    unittest.main()
