import os
from collections.abc import Iterator

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

mpl.use("Agg")
os.environ.setdefault("COVAT_BOT_FROM_EMAIL", "test@example.org")  # Required to import dldata


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    plt.close("all")
