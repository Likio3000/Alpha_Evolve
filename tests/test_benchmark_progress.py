import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import benchmark_progress as progress
from scripts import benchmark_sp500 as bench


@pytest.fixture
def fake_pipeline(monkeypatch, tmp_path):
    calls = []

    def pipeline(evo, bt, opts):
        calls.append(evo.seed)
        if evo.seed == 11 and calls.count(11) == 1:
            raise KeyboardInterrupt
        out = Path(opts.output_dir) / f"run_{evo.seed}"
        out.mkdir()
        (out / "SUMMARY.json").write_text(
            json.dumps({"best_metrics": {"Sharpe": evo.seed}})
        )
        return out

    monkeypatch.setattr(bench, "run_pipeline_programmatic", pipeline)
    monkeypatch.setattr(bench, "_resolve_data_dir", lambda path: str(tmp_path))
    return calls


def test_interrupted_retry_restores_order_and_checkpoints(
    tmp_path, monkeypatch, fake_pipeline
):
    monkeypatch.setattr(
        bench,
        "_run_checkpoint_backtests",
        lambda *a, **kw: {1: {"best_backtest_sharpe": 0.5}},
    )
    args = ["--seeds", "10:13", "--checkpoint-gens", "1", "--outdir", str(tmp_path)]
    with pytest.raises(KeyboardInterrupt):
        bench.main([*args, "--save-progress"])
    saved = next(tmp_path.glob("*/progress.json"))
    original = saved.read_bytes()
    assert [r["seed"] for r in json.loads(original)["records"]] == [10]
    assert bench.main([*args, "--resume-from", str(saved)]) == 0
    assert fake_pipeline == [10, 11, 11, 12]
    assert saved.read_bytes() == original
    output = next(tmp_path.glob("*/summary.json")).parent
    assert output != saved.parent
    assert pd.read_csv(output / "runs.csv")["seed"].tolist() == [10, 11, 12]
    assert pd.read_csv(output / "checkpoint_runs.csv")["seed"].tolist() == [10, 11, 12]
    assert (
        json.loads((output / "runs.json").read_text())[0]
        == json.loads(original)["records"][0]
    )
    assert (
        json.loads((output / "summary.json").read_text())["best_backtest_sharpe"][
            "mean"
        ]
        == 11
    )


def test_default_runs_without_saving(tmp_path, fake_pipeline):
    assert bench.main(["--outdir", str(tmp_path)]) == 0
    assert fake_pipeline == [0, 1]
    assert not list(tmp_path.glob("*/progress.json"))


def test_incomplete_checkpoint_does_not_advance(tmp_path, fake_pipeline):
    with pytest.raises(RuntimeError, match="Incomplete outputs"):
        bench.main(
            ["--outdir", str(tmp_path), "--checkpoint-gens", "1", "--save-progress"]
        )
    assert not list(tmp_path.glob("*/progress.json"))


def test_incompatible_inputs_or_corruption_fail_before_running(tmp_path, fake_pipeline):
    data = tmp_path / "one.csv"
    data.write_text("AAA")
    args = ["--outdir", str(tmp_path), "--seeds", "10:12"]
    with pytest.raises(KeyboardInterrupt):
        bench.main([*args, "--save-progress"])
    saved = next(tmp_path.glob("*/progress.json"))
    retry = [*args, "--resume-from", str(saved)]
    for flags in [["--pop-size", "123"], ["--seeds", "11,10"], ["--skip-plots"]]:
        with pytest.raises(SystemExit, match="inputs changed"):
            bench.main([*retry, *flags])
    data.write_text("BBB")
    with pytest.raises(SystemExit, match="inputs changed"):
        bench.main(retry)
    data.write_text("AAA")
    saved.write_text(saved.read_text().replace('"seed": 10', '"seed": 11'))
    with pytest.raises(SystemExit, match="checksum"):
        bench.main(retry)
    assert fake_pipeline == [10, 11]


def test_atomic_write_failure_keeps_previous_state(tmp_path, monkeypatch):
    target = tmp_path / "progress.json"
    progress.save(target, "sig", [])
    original = target.read_bytes()

    def fail_replace(*args):
        raise OSError("simulated failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated failure"):
        progress.save(target, "sig", [{"seed": 11}])
    assert target.read_bytes() == original
    assert list(tmp_path.iterdir()) == [target]


def test_missing_run_summary_is_rejected(tmp_path, fake_pipeline):
    args = ["--outdir", str(tmp_path), "--seeds", "10:12"]
    with pytest.raises(KeyboardInterrupt):
        bench.main([*args, "--save-progress"])
    saved = next(tmp_path.glob("*/progress.json"))
    run_dir = json.loads(saved.read_text())["records"][0]["run_dir"]
    (Path(run_dir) / "SUMMARY.json").unlink()
    with pytest.raises(SystemExit, match="missing run summary"):
        bench.main([*args, "--resume-from", str(saved)])
    assert fake_pipeline == [10, 11]


def test_code_changes_invalidate_progress(tmp_path):
    config = tmp_path / "example.toml"
    config.write_text("[evolution]")
    source = tmp_path / "src" / "alpha_evolve" / "example.py"
    source.parent.mkdir(parents=True)
    source.write_text("size = 1")
    before = progress.fingerprint(tmp_path, config, set(), {})
    source.write_text("size = 2")
    assert progress.fingerprint(tmp_path, config, set(), {}) != before
