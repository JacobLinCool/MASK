from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy  # noqa: F401
    import scipy  # noqa: F401
except ImportError:
    scoring = None
else:
    path = ROOT / "scripts" / "score_attribution_predictions.py"
    spec = importlib.util.spec_from_file_location("score_attribution_predictions", path)
    assert spec and spec.loader
    scoring = importlib.util.module_from_spec(spec)
    sys.modules["score_attribution_predictions"] = scoring
    spec.loader.exec_module(scoring)


@unittest.skipIf(scoring is None, "scoring tests require NumPy and SciPy")
class ScoringTests(unittest.TestCase):
    def test_development_duration_is_not_hardcoded_to_one_hour(self) -> None:
        duration = scoring.paired_development_duration(
            {"duration": 1234.5},
            {"duration": 1234.5},
            "ami-es2003a-array1-01",
        )
        self.assertEqual(duration, 1234.5)

    def test_short_identical_development_rttm_scores_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.rttm"
            hypothesis = root / "hypothesis.rttm"
            content = (
                "SPEAKER sample 1 0.0 0.8 <NA> <NA> A <NA> <NA>\n"
                "SPEAKER sample 1 1.0 0.8 <NA> <NA> B <NA> <NA>\n"
            )
            reference.write_text(content)
            hypothesis.write_text(content)
            result = scoring.attribution_accuracy(
                reference,
                hypothesis,
                duration=2.0,
            )
            self.assertEqual(result["value"], 1.0)


if __name__ == "__main__":
    unittest.main()
