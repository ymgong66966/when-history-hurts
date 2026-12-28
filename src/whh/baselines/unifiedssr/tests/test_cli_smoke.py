import sys
from pathlib import Path

import pytest


from whh.baselines.unifiedssr.cli import main


@pytest.mark.parametrize("model", ["ussr", "ussr_plus"])
def test_smoke_protocol_a_both_and_protocol_b(model):
    """End-to-end: synthetic fixture -> train 1 epoch -> Protocol A
    (test_neg on AND off) -> Protocol B. Not a real result (SMOKE); this
    only proves the whole code path runs for both vendored models.
    """
    report = main(["--model", model, "--smoke", "--num_epoch", "1", "--eval_mode", "full", "--seed", "0"])
    assert report["smoke"] is True
    regime = report["regimes"]["full"]

    protocol_a = regime["protocol_a"]
    assert set(protocol_a) == {"True", "False"}
    for entry in protocol_a.values():
        assert entry["n"] > 0
        assert len(entry["hit_at_k"]) == len(entry["k_list"])
        assert all(0.0 <= h <= 1.0 for h in entry["hit_at_k"])
        assert all(0.0 <= v <= 1.0 for v in entry["ndcg_at_k"])

    protocol_b = regime["protocol_b"]
    assert protocol_b["n"] > 0
    assert 0.0 <= protocol_b["mrr"] <= 1.0
    assert 0.0 <= protocol_b["p1"] <= 1.0
    assert 0.0 <= protocol_b["ndcg10"] <= 1.0


@pytest.mark.parametrize("model", ["ussr", "ussr_plus"])
def test_smoke_out_of_user_regime_runs(model):
    report = main(["--model", model, "--smoke", "--num_epoch", "1", "--eval_mode", "out_of_user", "--seed", "0"])
    regime = report["regimes"]["out_of_user"]
    assert regime["protocol_a"]["True"]["n"] > 0
    assert regime["protocol_b"]["n"] >= 0  # held-out users may occasionally yield few/no usable sessions
