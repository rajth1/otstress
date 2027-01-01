"""Run every command shown in the README and the NEPSE example.

Commands are in `bash` blocks. A `text` block after one holds lines that the
output must contain.
"""

import re
import shlex
import shutil
from pathlib import Path

import pytest

from otstress import StressTest, cli, prepare

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("page", ["README.md", "docs/nepse-example.md"])
def test_commands_and_their_output(page, tmp_path, monkeypatch, capsys):
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    (tmp_path / "data").mkdir()
    shutil.copy(ROOT / "data" / "nepse_index.csv", tmp_path / "data")
    monkeypatch.chdir(tmp_path)

    text = (ROOT / page).read_text(encoding="utf-8")
    blocks = re.findall(r"```(bash|text)\n(.*?)```", text, flags=re.DOTALL)
    assert sum(kind == "bash" for kind, _ in blocks) >= 4
    output = ""
    for kind, block in blocks:
        if kind == "bash":
            words = shlex.split(block)
            assert words[0] == "otstress"
            assert cli.main(words[1:]) == 0
            output = capsys.readouterr().out
        else:
            for line in block.strip("\n").splitlines():
                assert line in output
    assert list(tmp_path.glob("*.html"))


def test_python_example_numbers():
    returns = prepare(ROOT / "examples" / "prices.csv", "wide").returns
    test = StressTest(returns, [0.30, 0.25, 0.20, 0.15, 0.10], beta=0.05, p=2)
    assert str(test.cvar).startswith("0.01938")
    breach = test.breach(0.05)
    assert str(breach.epsilon).startswith("0.01443")
    worst = test.worst(breach.epsilon)
    assert worst.contributions.sum() == pytest.approx(worst.cvar)
