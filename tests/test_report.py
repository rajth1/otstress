import re
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest

from otstress import InputError, StressTest, build_report, cli, data

NASTY = '<script>alert("x")</script>&$a$'


def sample(names=("A", "B", "C"), n=80):
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2026-01-01", periods=n, name="date")
    return pd.DataFrame(rng.normal(0, 0.01, (n, len(names))), index=days, columns=list(names))


class Tags(HTMLParser):
    def __init__(self, page):
        super().__init__()
        self.tags, self.text, self.open = [], "", []
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, text):
        self.text += text


def test_report_is_self_contained_and_complete():
    st = StressTest(sample(), [0.5, 0.3, 0.2])
    page = build_report(st, 0.05)
    tags = Tags(page)
    images = [a["src"] for t, a in tags.tags if t == "img"]
    assert len(images) == 2 and all(s.startswith("data:image/svg+xml;base64,") for s in images)
    assert not [t for t, _ in tags.tags if t in ("script", "link", "iframe")]
    assert not re.search(r'(src|href)="(?!data:)', page)
    for part in ("Worst shifted days", "Limitations", "Data quality", "too small"):
        assert part in tags.text
    assert f"{st.breach(0.05).epsilon:.4g}" in tags.text
    assert build_report(st, 0.05) == page


def test_names_from_files_are_escaped(tmp_path):
    returns = sample((NASTY, "B"))
    path = tmp_path / "r.csv"
    data.write_returns(returns, path)
    prepared = data.prepare(path, "returns")
    quality = prepared.quality | {"source": NASTY}
    quality["possible_corporate_actions"] = [
        {"symbol": NASTY, "end": NASTY, "return": -0.2, "reason": NASTY}
    ]
    page = build_report(StressTest(returns, [0.5, 0.5]), 0.05, quality=quality, title=NASTY)
    tags = Tags(page)
    assert "script" not in [t for t, _ in tags.tags]
    assert NASTY in tags.text


@pytest.mark.parametrize(
    "limit, kwargs, words",
    [
        (0.0, {}, "already reaches"),
        (2.0, {}, "cannot be reached"),
        (0.05, {"radius": 0.0}, "used as it is"),
        (0.05, {"radius": 0.01}, "At radius 0.01"),
    ],
)
@pytest.mark.parametrize("p", [1, 2])
def test_every_breach_status(limit, kwargs, words, p):
    st = StressTest(sample(), [0.5, 0.7, -0.2], p=p, upper=1)
    assert words in Tags(build_report(st, limit, **kwargs)).text


def test_report_when_calibration_is_impossible():
    tiny = StressTest(sample(n=10), [1, 0, 0])
    assert "cannot be calibrated" in Tags(build_report(tiny, 0.05)).text
    assert "cannot be calibrated" in Tags(build_report(StressTest(sample(), [0, 0, 0]), 0.05)).text


def test_many_assets_are_cut_in_the_chart_but_not_in_the_table():
    names = [f"S{i}" for i in range(40)]
    page = build_report(StressTest(sample(names), np.full(40, 1 / 40)), 0.05)
    assert all(f"<td>{name}</td>" in page for name in names)


def test_report_command_finds_the_quality_file(tmp_path, capsys):
    prices = 100 * (1 + sample()).cumprod()
    prices.to_csv(tmp_path / "p.csv", date_format="%Y-%m-%d")
    out = str(tmp_path / "r.csv")
    assert cli.main(["prepare", str(tmp_path / "p.csv"), "--layout", "wide", "--out", out]) == 0
    args = ["report", out, "--equal-weights", "--limit", "0.05", "--out", str(tmp_path / "x.html")]
    assert cli.main(args) == 0
    assert "Source: p.csv" in (tmp_path / "x.html").read_text()
    other = data.read_returns(out).iloc[:-1]
    with pytest.raises(InputError, match="different returns"):
        data.read_quality(tmp_path / "r.quality.json", other)
    (tmp_path / "r.quality.json").write_text("[]")
    assert cli.main(args) == 2
    assert "not a quality report" in capsys.readouterr().err
