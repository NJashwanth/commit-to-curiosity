import io

import bench


def test_run_and_table_small():
    rows = bench.run(["moons", "diabetes"], n_estimators=5, n_samples=120)
    assert len(rows) == 6
    moons = [r for r in rows if r["dataset"] == "moons"]
    assert all(r["metric"] == "accuracy" and 0.5 < r["ours"] <= 1.0 for r in moons)
    diabetes = [r for r in rows if r["dataset"] == "diabetes"]
    assert all(r["metric"] == "RMSE" and r["ours"] > 0 for r in diabetes)
    text = bench.table(rows)
    assert text.count("\n") == 7 and "Time ratio" in text


def test_table_handles_zero_time():
    row = {"dataset": "d", "model": "m", "metric": "RMSE", "ours": 1, "sklearn": 1, "ours_s": 1, "sklearn_s": 0}
    assert "infx" in bench.table([row])


def test_sklearn_models_match_settings():
    gbm = bench.sklearn_model("gbm", "regression", n_estimators=7)
    assert gbm.n_estimators == 7 and gbm.max_depth == 3
    forest = bench.sklearn_model("forest", "classification", n_estimators=3)
    assert forest.n_estimators == 3


def test_main_writes_results_and_plots(tmp_path):
    out = io.StringIO()
    bench.main(
        ["--plot", "--n-estimators", "3", "--n-samples", "100", "--data", "circles"],
        out=out,
        docs=tmp_path,
    )
    text = out.getvalue()
    assert "| circles | gbm |" in text and "Learning curves" in text
    results = (tmp_path / "results.md").read_text()
    assert "## Learning curves" in results
    for name in (
        "learning_curve_friedman.png",
        "learning_curve_moons.png",
        "decision_boundaries.png",
        "importances_friedman.png",
    ):
        assert (tmp_path / name).stat().st_size > 1000


def test_main_without_plot(tmp_path):
    bench.main(["--n-estimators", "2", "--n-samples", "80", "--data", "moons"], out=io.StringIO(), docs=tmp_path)
    assert "Learning curves" not in (tmp_path / "results.md").read_text()
    assert not (tmp_path / "decision_boundaries.png").exists()


def test_best_stages_reports_each_rate():
    curves = bench.learning_curve_data(n_estimators=4, rates=(0.1, 0.5), n_samples=100)
    summary = bench.best_stages(curves)
    assert summary.count("\n") == 3
    assert "friedman, lr 0.5" in summary and "moons, lr 0.1" in summary
