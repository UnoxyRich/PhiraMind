from zipfile import ZipFile

import pytest

from phiramind.collect import download, read_chart


def test_info_wins_and_nested_chart_is_read_without_extraction(tmp_path):
    path = tmp_path / "example.pez"
    with ZipFile(path, "w") as archive:
        archive.writestr("inner/info.yml", "chart: map.JSON")
        archive.writestr("inner/map.JSON", b"X" * 123)
        archive.writestr("inner/extra.json", b"Y" * 1000)
        archive.writestr("../unwanted", b"Z")
    assert read_chart(path) == b"X" * 123
    assert list(tmp_path.iterdir()) == [path]


def test_missing_chart(tmp_path):
    path = tmp_path / "example.pez"
    with ZipFile(path, "w") as archive:
        archive.writestr("extra.json", b"{}")
    with pytest.raises(ValueError, match="missing chart"):
        read_chart(path)


def test_disallow_unrelated_hosts(tmp_path):
    with pytest.raises(ValueError, match="host"):
        download(tmp_path, {"file": "https://example.org/test.pez"})
