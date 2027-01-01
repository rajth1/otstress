"""The commands, and recomputing results from nothing but the files."""

import json

import numpy as np
import pandas as pd
import pytest
from helpers import check_output

from otstress import cli


@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2026-01-01", periods=61)
    prices = 100 * np.cumprod(1 + rng.normal(0, 0.02, (61, 3)), axis=0)
    table = pd.DataFrame(prices, index=days.rename("date"), columns=["AAA", "BBB", "CCC"])
    table.to_csv(tmp_path / "prices.csv", date_format="%Y-%m-%d")
    (tmp_path / "w.csv").write_text("symbol,weight\nCCC,-0.2\nAAA,0.7\nBBB,0.5\n")
    (tmp_path / "w2.csv").write_text("symbol,weight\nCCC,0\nAAA,1\nBBB,0\n")
    args = ["prepare", tmp_path / "prices.csv", "--layout", "wide", "--out", tmp_path / "r.csv"]
    assert cli.main([str(a) for a in args]) == 0
    return tmp_path


def run(capsys, *args):
    capsys.readouterr()
    code = cli.main([str(a) for a in args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize("p, scale", [(1, "unit"), (2, "unit"), (1, "vol"), (2, "vol")])
def test_results_can_be_recomputed_from_the_files(files, capsys, p, scale):
    args = [files / "r.csv", "--weights", files / "w.csv", "--p", p, "--scale", scale]
    args += ["--floor", "-0.1", "--cap", "0.08", "--json"]
    code, out, _ = run(capsys, "scenarios", *args, "--limit", "0.07", "--out", files / "s.csv")
    assert code == 0
    answer = json.loads(out)
    assert answer["worst_cvar"] == pytest.approx(0.07, abs=1e-9)

    returns = pd.read_csv(files / "r.csv")
    table = pd.read_csv(files / "s.csv")
    shares = pd.read_csv(files / "s.contributions.csv")
    X = returns.drop(columns="date").to_numpy()
    scales = X.std(axis=0) if scale == "vol" else np.ones(3)
    check_output(
        table,
        X,
        shares["weight"].to_numpy(),
        0.05,
        answer["radius"],
        p,
        scales,
        -0.1,
        0.08,
        0.07,
        shares.set_index("symbol")["contribution"],
        list(returns["date"]),
    )
    assert shares["share"].sum() == pytest.approx(1)


def test_worst_and_breach_agree(files, capsys):
    args = [files / "r.csv", "--weights", files / "w.csv", "--json"]
    _, out, _ = run(capsys, "breach", *args, "--limit", "0.08")
    breach = json.loads(out)
    _, out, _ = run(capsys, "worst", *args, "--radius", repr(breach["radius"]))
    worst = json.loads(out)
    assert worst["worst_cvar"] == pytest.approx(0.08, abs=1e-9)
    settings = worst["settings"]
    assert (settings["beta"], settings["p"], settings["scale"]) == (0.05, 2, "unit")
    assert settings["lower"]["AAA"] == -1 and settings["upper"]["AAA"] is None
    assert settings["weights"] == {"AAA": 0.7, "BBB": 0.5, "CCC": -0.2}


def test_readable_output_states_the_settings(files, capsys):
    base = [files / "r.csv", "--equal-weights", "--p", "1", "--confidence", "0.9"]
    for command in (
        ["worst", *base, "--radius", "0.01"],
        ["breach", *base, "--limit", "0.06"],
        ["scenarios", *base, "--radius", "0.01", "--out", files / "s.csv"],
        ["compare", *base, "--limit", "0.06"],
        ["calibrate", *base],
    ):
        code, out, _ = run(capsys, *command)
        assert code == 0
        assert "beta = 0.1" in out and "p = 1" in out and "floor -1" in out, command
    _, out, _ = run(capsys, "worst", *base, "--radius", "0.01")
    assert "n/a" in out and "infinite" in out


def test_breach_statuses(files, capsys):
    base = ["breach", files / "r.csv", "--equal-weights"]
    assert "already reaches" in run(capsys, *base, "--limit", "0")[1]
    assert "cannot be reached" in run(capsys, *base, "--limit", "1.5")[1]
    answer = json.loads(run(capsys, *base, "--limit", "1.5", "--json")[1])
    assert answer["status"] == "unreachable" and answer["radius"] is None


def test_compare(files, capsys):
    weights = ["--weights", files / "w.csv", files / "w2.csv", "--equal-weights"]
    args = ["compare", files / "r.csv", *weights, "--radii", "0,0.01", "--limit", "0.06"]
    code, out, _ = run(capsys, *args, "--json", "--out", files / "c.csv")
    assert code == 0
    answer = json.loads(out)
    assert list(answer["worst_cvar"]) == ["w", "w2", "equal"]
    _, single, _ = run(
        capsys, "worst", files / "r.csv", "--weights", files / "w.csv", "--radius", "0.01", "--json"
    )
    assert answer["worst_cvar"]["w"][1] == json.loads(single)["worst_cvar"]
    table = pd.read_csv(files / "c.csv")
    assert table["equal"].tolist() == pytest.approx(answer["worst_cvar"]["equal"], rel=1e-14)
    assert answer["breach"]["w2"]["status"] == "reached"


def test_calibrate(files, capsys):
    args = ["calibrate", files / "r.csv", "--equal-weights"]
    answer = json.loads(run(capsys, *args, "--json")[1])
    assert answer["suggested_radius"] > 0 and answer["mean_block"] == 4
    assert json.loads(run(capsys, *args, "--json")[1]) == answer
    _, out, _ = run(capsys, *args)
    # The limitation is always next to the number, and nothing is promised.
    assert "approximate and tends to be too small" in out
    assert "guarantee" not in out


def test_warning_when_weights_do_not_sum_to_one(files, capsys):
    (files / "half.csv").write_text("symbol,weight\nAAA,0.5\nBBB,0\nCCC,0\n")
    code, _, err = run(
        capsys, "worst", files / "r.csv", "--weights", files / "half.csv", "--radius", "0"
    )
    assert code == 0 and "sum to 0.5" in err


@pytest.mark.parametrize(
    "args, message",
    [
        (["worst", "--radius", "0.01"], "--weights FILE or --equal-weights"),
        (["worst", "--equal-weights", "--radius", "-1"], "radius"),
        (["worst", "--equal-weights", "--radius", "nan"], "radius"),
        (["worst", "--equal-weights", "--radius", "1e200"], "too large"),
        (["worst", "--equal-weights", "--radius", "0", "--confidence", "95"], "confidence"),
        (["worst", "--equal-weights", "--radius", "0", "--floor", "-0.001"], "outside its bounds"),
        (["breach", "--equal-weights", "--limit", "inf"], "limit"),
        (["scenarios", "--equal-weights", "--limit", "2"], "cannot be reached"),
        (["compare", "--equal-weights", "--radii", "a,b"], "comma-separated"),
        (["compare"], "give the portfolios"),
        (["calibrate", "--equal-weights", "--level", "90"], "level"),
        (["calibrate", "--equal-weights", "--resamples", "5"], "100 resamples"),
        (["calibrate", "--equal-weights", "--block", "0"], "block"),
        (["calibrate", "--equal-weights", "--seed", "-1"], "seed"),
        (["calibrate", "--equal-weights", "--confidence", "0.999"], "cannot be calibrated"),
    ],
)
def test_bad_input(files, capsys, args, message):
    code, _, err = run(capsys, args[0], files / "r.csv", *args[1:])
    assert code != 0
    assert message in err
