"""Tests of scancount. Run from the tool folder:  python -m pytest tests
The model fits use short sampling: they check the plumbing, not the accuracy
(the paper reports the accuracy)."""
import hashlib
from pathlib import Path

import pytest

import scancount
from scancount import InputError, estimate, forecast, read_scans
from scancount import _model
from scancount.cli import main

HERE = Path(__file__).resolve().parent
QUICK = dict(draws=300, tune=300, chains=2)
EXAMPLE = Path(scancount.__file__).with_name("example.csv")


def test_model_is_the_papers_model():
    """_model.py must be the paper's src/corrected.py, byte for byte."""
    paper = HERE.parents[1] / "src" / "corrected.py"
    if not paper.exists():
        pytest.skip("not inside the paper's repository")
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(paper) == digest(Path(_model.__file__))


def test_read_scans(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("scan,model,finding\nr1,a,x\nr1,a,y\nr2,a,x\nr3,b,\n")
    sets, models, labels = read_scans(f)
    assert labels == ["r1", "r2", "r3"]
    assert sets == [{"x", "y"}, {"x"}, set()]
    assert models == ["a", "a", "b"]


def test_read_scans_rejects_two_models_for_one_scan(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("scan,model,finding\nr1,a,x\nr1,b,y\n")
    with pytest.raises(InputError):
        read_scans(f)


def test_read_scans_rejects_missing_columns(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("run,finding\nr1,x\n")
    with pytest.raises(InputError):
        read_scans(f)


def test_nothing_found_is_refused():
    with pytest.raises(InputError):
        estimate([set(), set()], ["a", "a"], **QUICK)


def test_estimate_matches_the_papers_decision():
    sets, models, _ = read_scans(EXAMPLE)
    r = estimate(sets, models, **QUICK)
    paper = _model.fit(sets, models, **QUICK)
    assert r["decision"] == paper["decision"]
    assert r["total"]["median"] == paper["est"]
    assert r["found"] == 17 and r["scans"] == 9 and r["models"] == 3
    assert r["total"]["lo95"] >= r["found"]
    assert 0 < r["completeness"]["lo95"] <= r["completeness"]["median"] <= r["completeness"]["hi95"] <= 1
    assert abs(r["p_target"] - paper["p_stop80"]) < 1e-12


def test_forecast():
    sets, models, _ = read_scans(EXAMPLE)
    r = forecast(sets, models, more_runs={"model-a": 1}, new_models=2, **QUICK)
    fc = r["forecast"]
    assert fc["q10"] <= fc["q50"] <= fc["q90"]
    assert 0 <= fc["p_any"] <= 1
    assert len(fc["spec"]) == 3


def test_forecast_unknown_model():
    sets, models, _ = read_scans(EXAMPLE)
    with pytest.raises(InputError):
        forecast(sets, models, more_runs={"model-z": 1}, **QUICK)


def test_cli_example_and_bad_input(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["example"]) == 0
    assert (tmp_path / "example.csv").exists()
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    assert main(["estimate", "bad.csv", "--quick"]) == 2
