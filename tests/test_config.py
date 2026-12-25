import pytest

from pBrain.common import CONFIG, DATA, config, read
from starter.budget import table


def test_registry():
    c = config()
    assert c.patterns["dense"] == "A" * 12
    row = table(read(CONFIG))["dense"]
    assert row["parameters"] == 10098944
    assert row["cache_bytes"]["128"] == 3 * 2**20
    with pytest.raises(ValueError):
        config(paths=[DATA, DATA / "out"])


@pytest.mark.parametrize(
    "key,value",
    [
        ("id", "mqa"),
        ("pattern", "Z" * 12),
        ("pattern", "A"),
        ("width", 251),
        ("initial_microbatch", 7),
        ("eps", float("nan")),
        ("weight_decay", -1),
    ],
)
def test_reject(key, value):
    c = read(CONFIG)
    part = (
        c["models"][0]
        if key in {"id", "pattern"}
        else c
        if key == "width"
        else c["train"]
    )
    part[key] = value
    with pytest.raises(ValueError):
        config(c)
