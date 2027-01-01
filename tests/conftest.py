import json
from pathlib import Path

import numpy as np
import pytest

from otstress import data

ROOT = Path(__file__).resolve().parent.parent
BANK_FILE = ROOT / "data" / "private" / "bank_prices.csv"
# Expected bank results stay out of Git, like the bank data itself.
BANK_EXPECTED = ROOT / "data" / "private" / "bank_expected.json"
INDEX_FILE = ROOT / "data" / "nepse_index.csv"
INDEX_RAW_FILE = ROOT / "data" / "nepse_index_raw.csv"


@pytest.fixture(scope="session")
def banks():
    if not BANK_FILE.exists():
        pytest.skip("private bank data is not available")
    return data.prepare(BANK_FILE, "long", date_col="business_date", value_col="close_price")


@pytest.fixture(scope="session")
def bank_returns(banks):
    X = banks.returns.to_numpy()
    return X, np.full(X.shape[1], 1 / X.shape[1])


@pytest.fixture(scope="session")
def bank_expected(banks):
    return json.loads(BANK_EXPECTED.read_text())


@pytest.fixture(scope="session")
def index():
    return data.prepare(INDEX_FILE, "series")
