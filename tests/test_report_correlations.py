import json

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_completed_runs, fit_scaling_laws, scientific_compare


@pytest.mark.parametrize(
    "report", [analyze_completed_runs, fit_scaling_laws, scientific_compare]
)
def test_upper_triangle_in_run_reports(tmp_path, report):
    (tmp_path / "SUMMARY.json").write_text("{}")
    bt = tmp_path / "backtest_portfolio_csvs"
    bt.mkdir()
    path = bt / "return_corr_matrix.csv"
    names = ["a", "b", "c"]
    matrix = pd.DataFrame(
        [[1, -0.999, 0.125], [0, 1, -0.5], [0, -0.5, 1]],
        index=names,
        columns=names,
    )
    matrix.to_csv(path)
    (bt / "ensemble_selection.json").write_text(json.dumps({"members": ["b", "c"]}))
    stats = report._collect_run_metrics(tmp_path)
    assert stats["pair_mean_abs_corr"] == np.mean([0.999, 0.125, 0.5])
    assert stats["pair_max_abs_corr"] == 0.999
    assert stats["dup_pairs_ge_0_999"] == 1
    assert stats["ensemble_mean_abs_corr"] == stats["ensemble_max_abs_corr"] == 0.5

    matrix.iloc[0, 2] = np.nan
    matrix.to_csv(path)
    stats = report._collect_run_metrics(tmp_path)
    assert np.isnan(stats["pair_mean_abs_corr"])
    assert np.isnan(stats["pair_max_abs_corr"])
    assert stats["dup_pairs_ge_0_999"] == 1

    matrix.iloc[:1, :1].to_csv(path)
    stats = report._collect_run_metrics(tmp_path)
    for key in ("pair_mean_abs_corr", "dup_pairs_ge_0_999", "ensemble_max_abs_corr"):
        assert np.isnan(stats[key])
