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


def test_locked_collection_verifies_cached_media_and_preserves_previous_index(tmp_path):
    import json

    from phiramind.collect import restore

    packages = tmp_path / "packages"
    packages.mkdir()
    path = packages / "83.pez"
    with ZipFile(path, "w") as archive:
        archive.writestr("notes.json", b"abc" * 40)
    record = download(packages, {"id": 83, "file": "https://phira.5wyxi.com/files/83"})
    lock = tmp_path / "lock.jsonl"
    lock.write_text(json.dumps(record))
    restore(tmp_path, lock)
    index = tmp_path / "downloads.jsonl"
    assert json.loads(index.read_text()) == record
    with ZipFile(path, "a") as archive:
        archive.writestr("changed.mp3", b"added")
    with pytest.raises(RuntimeError, match="83"):
        restore(tmp_path, lock)
    assert json.loads(index.read_text()) == record
    with pytest.raises(ValueError, match="Archive checksum"):
        download(packages, record)
