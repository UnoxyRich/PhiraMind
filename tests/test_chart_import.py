import io
import wave
from zipfile import ZipFile

import pytest

from scripts.catalog import Catalog
from scripts.chart_import import Imports
from scripts.studio import launch_command


def sample_chart():
    audio = io.BytesIO()
    with wave.open(audio, "wb") as track:
        track.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        track.writeframes(b"\0" * 16000)
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("info.yml", "name: Local demo\nmusic: song.wav\nchart: notes.json\nlevel: AT 18\n")
        archive.writestr(
            "notes.json", '{"judgeLineList":[{"notesAbove":[{"type":1},{"type":3}],"notesBelow":[]}]}'
        )
        archive.writestr("song.wav", audio.getvalue())
    return data.getvalue()


def test_import_reopens_and_launches_exact_local_package(tmp_path):
    cat = Catalog(tmp_path / "empty")
    library = Imports(tmp_path / "imports", cat)
    content = sample_chart()
    row = library.add(io.BytesIO(content), len(content))
    assert row["difficulty"] == 18 and row["duration"] == 1
    assert row["counts"] == [1, 1, 0, 0]
    assert cat.paths[row["id"]].read_bytes() == content
    assert library.add(io.BytesIO(content), len(content)) == row
    cmd = launch_command(cat, row["id"], tmp_path / "run", tmp_path / "work", desktop=True)
    assert cmd[cmd.index("--chart") + 1] == str(cat.paths[row["id"]])
    assert "--audio" in cmd and "--no-replay" in cmd and "--fixed" in cmd
    fresh = Catalog(tmp_path / "empty")
    Imports(tmp_path / "imports", fresh)
    assert fresh.rows[row["id"]] == row


def test_rejects_incomplete_and_unsafe_archives(tmp_path):
    cat = Catalog(tmp_path / "empty")
    library = Imports(tmp_path / "imports", cat)
    with pytest.raises(ValueError, match="incomplete"):
        library.add(io.BytesIO(b"abc"), 5)
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("../escaped", "bad")
    with pytest.raises(ValueError, match="unsafe"):
        library.add(io.BytesIO(archive.getvalue()), len(archive.getvalue()))
    assert not list((tmp_path / "imports").iterdir())
