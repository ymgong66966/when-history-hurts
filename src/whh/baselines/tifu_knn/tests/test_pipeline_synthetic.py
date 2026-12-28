from whh.baselines.tifu_knn.data import generate_synthetic_fixture
from whh.baselines.tifu_knn.pipeline import POPULARITY_ARM, bootstrap_report, decoy_diagnostic_report, run
from whh.baselines.tifu_knn.qa import sample_sessions_per_class, worked_example
from whh.baselines.tifu_knn.schema import TEST
from whh.baselines.tifu_knn.tifu_knn import PRESETS


def test_run_produces_synthetic_tagged_results():
    data = generate_synthetic_fixture()
    result = run(data)
    assert result.synthetic is True
    assert len(result.pair_results) == len(data.labels)


def test_every_arm_present_per_pair():
    data = generate_synthetic_fixture()
    result = run(data)
    for pr in result.pair_results:
        assert POPULARITY_ARM in pr.metrics_by_arm
        assert "random" in pr.metrics_by_arm
        for cfg in PRESETS:
            assert cfg.name in pr.metrics_by_arm


def test_bootstrap_report_runs_overall_and_by_class():
    data = generate_synthetic_fixture()
    result = run(data)
    out = bootstrap_report(result, PRESETS[0].name, POPULARITY_ARM, part=TEST)
    assert "mrr" in out
    assert out["_synthetic"] is True


def test_decoy_diagnostic_report_shape():
    data = generate_synthetic_fixture()
    result = run(data)
    out = decoy_diagnostic_report(result, PRESETS[0].name, POPULARITY_ARM, part=TEST)
    assert "n_pairs" in out
    assert "diff" in out


def test_sample_sessions_per_class_is_deterministic():
    data = generate_synthetic_fixture()
    result = run(data)
    s1 = sample_sessions_per_class(result.pair_results, per_class=5, seed=1)
    s2 = sample_sessions_per_class(result.pair_results, per_class=5, seed=1)
    for cls in s1:
        assert [r.session_id for r in s1[cls]] == [r.session_id for r in s2[cls]]


def test_worked_example_fields():
    data = generate_synthetic_fixture()
    result = run(data)
    ex = worked_example(result.pair_results[0], PRESETS[0].name, POPULARITY_ARM)
    assert "base_metrics" in ex and "arm_metrics" in ex
    assert set(ex["base_metrics"].keys()) == {"mrr", "hits@1", "hits@3", "hits@5", "ndcg@10", "recall@10"}
