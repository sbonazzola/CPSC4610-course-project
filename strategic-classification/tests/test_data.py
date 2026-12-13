import pytest

from strategic import data


@pytest.mark.skipif(not (data.DATA_DIR / "X.csv").exists(),
                    reason="run `python -m strategic.data` first")
def test_split_sizes():
    sizes = {split: len(data.load(split)[1]) for split in data.FILES}
    assert sizes == {"train": 4246, "val": 1415, "test": 1415}
    z, y = data.population()
    assert len(z) == 7076 and set(y) == {-1, 1}
