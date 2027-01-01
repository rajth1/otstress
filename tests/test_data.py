import json

import numpy as np
import pytest
from conftest import INDEX_FILE, INDEX_RAW_FILE

from otstress import cli, data
from otstress.errors import InputError


def write(tmp_path, text, name="in.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------- real data


def test_both_index_files_give_the_same_returns(index):
    raw = data.prepare(
        INDEX_RAW_FILE,
        "series",
        date_col="Date",
        value_col="Close",
        date_format="%m/%d/%Y",
        thousands=",",
        name="close",
    )
    assert len(index.returns) == 1583
    assert raw.returns.equals(index.returns)
    gaps = sorted(s["calendar_days"] for s in index.quality["long_or_spanning_returns"])
    assert gaps[-2:] == [47, 51]
    assert index.returns["close"].std(ddof=0) == pytest.approx(0.0142766492, abs=5e-11)


def test_bank_data(banks, bank_expected):
    q, expected = banks.quality, bank_expected["prepare"]
    assert list(banks.returns.shape) == expected["shape"]
    assert q["dates_in_file"] == expected["dates_in_file"]
    assert q["dates_used"] == expected["dates_used"]
    incomplete = {r["date"]: r["missing"] for r in q["removed_dates"] if r["probably_incomplete"]}
    assert incomplete == expected["incomplete"]
    partial = [r["missing"] for r in q["removed_dates"] if not r["probably_incomplete"]]
    assert len(partial) == expected["partial_dates"] and set(partial) <= {1, 2}
    spanning = sum(bool(s["removed_dates"]) for s in q["long_or_spanning_returns"])
    assert spanning == expected["returns_over_removed_dates"]
    worst = min(q["possible_corporate_actions"], key=lambda f: f["return"])
    symbol, drop = expected["largest_drop"]
    assert worst["symbol"] == symbol and worst["return"] == pytest.approx(drop, abs=5e-4)


# --------------------------------------------------------------- layouts


def test_long_and_wide_agree_and_order_does_not_matter(tmp_path):
    long = write(
        tmp_path,
        "date,symbol,close\n2026-01-02,B,50\n2026-01-01,A,100\n2026-01-02,A,110\n2026-01-01,B,40\n",
    )
    wide = write(tmp_path, "date,A,B\n2026-01-01,100,40\n2026-01-02,110,50\n", "wide.csv")
    a, b = data.prepare(long, "long").returns, data.prepare(wide, "wide").returns
    assert a.equals(b)
    np.testing.assert_allclose(a.to_numpy(), [[0.1, 0.25]], rtol=1e-14)


def test_returns_survive_a_round_trip(tmp_path, index):
    path = tmp_path / "r.csv"
    data.write_returns(index.returns, path)
    assert data.read_returns(path).equals(index.returns)


def test_gaps_are_never_filled(tmp_path):
    rows = ["date,A,B,C", "2026-01-01,10,10,10", "2026-01-02,11,,", "2026-01-03,12,12,"]
    rows += ["2026-01-04,13,13,13"]
    prepared = data.prepare(write(tmp_path, "\n".join(rows)), "wide")
    assert len(prepared.returns) == 1
    assert prepared.returns.iloc[0].tolist() == pytest.approx([0.3] * 3)
    removed = prepared.quality["removed_dates"]
    assert [r["probably_incomplete"] for r in removed] == [True, False]
    span = prepared.quality["long_or_spanning_returns"][0]
    assert span["removed_dates"] == ["2026-01-02", "2026-01-03"]


def test_gap_of_four_days_is_normal_and_five_is_reported(tmp_path):
    path = write(tmp_path, "date,close\n2026-01-01,1\n2026-01-05,1\n2026-01-10,1\n")
    spans = data.prepare(path, "series").quality["long_or_spanning_returns"]
    assert [s["calendar_days"] for s in spans] == [5]


def test_symbol_selection(tmp_path):
    path = write(tmp_path, "date,A,note,B\n2026-01-01,1,x,2\n2026-01-02,2,y,2\n")
    assert list(data.prepare(path, "wide", symbols=["B", "A"]).returns.columns) == ["B", "A"]
    with pytest.raises(InputError, match="no column named 'Z'"):
        data.prepare(path, "wide", symbols=["Z"])


def test_identical_duplicates_are_counted(tmp_path):
    path = write(tmp_path, "date,close\n2026-01-01,1\n2026-01-01,1\n2026-01-02,2\n")
    assert data.prepare(path, "series").quality["identical_duplicates_ignored"] == 1


def test_south_asian_digit_groups(tmp_path):
    path = write(tmp_path, 'date,close\n2026-01-01,"1,00,000"\n2026-01-02,"1,10,000.0"\n')
    returns = data.prepare(path, "series", thousands=",").returns
    assert returns.iloc[0, 0] == pytest.approx(0.1)


def test_corporate_action_rule(tmp_path):
    header = "date,A,B,C,D,E\n2026-01-01,100,100,100,100,100\n"
    relative = write(tmp_path, header + "2026-01-02,95,100,100,101,102\n")
    flags = data.prepare(relative, "wide").quality["possible_corporate_actions"]
    assert [f["symbol"] for f in flags] == ["A"]
    # Everything falls together by 9%: no flag. By 10%: all flagged.
    market = write(tmp_path, header + "2026-01-02,91,91,91,91,91\n")
    assert not data.prepare(market, "wide").quality["possible_corporate_actions"]
    crash = write(tmp_path, header + "2026-01-02,89,89,89,89,89\n")
    assert len(data.prepare(crash, "wide").quality["possible_corporate_actions"]) == 5


# ------------------------------------------------------------- bad input


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "empty"),
        ("date,close\n", "no rows"),
        ("date,close\n2026-01-01,1\n2026-01-01,2\n", "two different values"),
        ("date,close\n2026-01-01,0\n2026-01-02,2\n", "not positive"),
        ("date,close\n2026-01-01,-5\n2026-01-02,2\n", "not positive"),
        ("date,close\n2026-01-01,abc\n2026-01-02,2\n", "not a number"),
        ("date,close\n2026-01-01,nan\n2026-01-02,2\n", "not a number"),
        ("date,close\n2026-01-01,inf\n2026-01-02,2\n", "not a number"),
        ("date,close\n2026-01-01,1e999\n2026-01-02,2\n", "too large"),
        ('date,close\n2026-01-01,"1,234"\n2026-01-02,2\n', "thousands"),
        ("date,close\n04/05/2026,1\n2026-01-02,2\n", "not in ISO form"),
        ("date,close\n2026-01-01,1\n", "at least 2 needed"),
        ("date,close\n2026-01-01,1,9\n", "expected 2 columns"),
        ("date,close,close\n2026-01-01,1,9\n", "repeated column"),
        ("day,close\n2026-01-01,1\n", "no column named 'date'"),
    ],
)
def test_bad_price_files(tmp_path, capsys, text, message):
    path = write(tmp_path, text)
    with pytest.raises(InputError, match=message):
        data.prepare(path, "series")
    code = cli.main(["prepare", str(path), "--layout", "series", "--out", str(tmp_path / "o.csv")])
    assert code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "o.csv").exists()


def test_percent_returns_are_rejected(tmp_path):
    with pytest.raises(InputError, match="fractions"):
        data.prepare(write(tmp_path, "date,A\n2026-01-01,-2.5\n"), "returns")


def test_missing_file(tmp_path, capsys):
    assert cli.main(["prepare", str(tmp_path / "none.csv")]) == 2
    assert "none.csv" in capsys.readouterr().err


@pytest.mark.parametrize(
    "text, message",
    [
        ("symbol,weight\nA,0.5\nZ,0.5\n", "not in the returns: Z"),
        ("symbol,weight\nA,1\n", "no weight for B"),
        ("symbol,weight\nA,1\nA,1\nB,0\n", "appears twice"),
        ("symbol,weight\nA,x\nB,0\n", "not a number"),
    ],
)
def test_bad_weights(tmp_path, text, message):
    with pytest.raises(InputError, match=message):
        data.read_weights(write(tmp_path, text), ["A", "B"])


def test_weights_follow_symbol_order_and_warn(tmp_path):
    path = write(tmp_path, "symbol,weight\nB,-0.5\nA,1.2\n")
    weights, warnings = data.read_weights(path, ["A", "B"])
    assert weights.tolist() == [1.2, -0.5]
    assert "0.7" in warnings[0]


def test_prepare_command(tmp_path, capsys):
    out = tmp_path / "r.csv"
    assert cli.main(["prepare", str(INDEX_FILE), "--layout", "series", "--out", str(out)]) == 0
    assert "1583 returns" in capsys.readouterr().out
    quality = json.loads((tmp_path / "r.quality.json").read_text())
    assert quality["returns_per_symbol"] == 1583
    assert len(data.read_returns(out)) == 1583
