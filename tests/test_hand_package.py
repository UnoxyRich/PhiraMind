"""Portable copies keep the adjacent movies and never collect arbitrary local files."""

from zipfile import ZipFile

import pytest

from scripts.hand_package import archive, build


def test_archive_preserves_relative_movie_paths_and_previous_complete_copy(tmp_path):
    path = tmp_path / "hands.zip"
    clip = tmp_path / "source.mp4"
    clip.write_bytes(b"screen")
    files = {"Evidence/physical/eight.mp4": clip}
    archive(path, "Hands", files, "<title>3D</title>")
    first = path.read_bytes()
    with ZipFile(path) as reader:
        assert reader.read("Hands/Evidence/physical/eight.mp4") == b"screen"
        assert reader.read("Hands/Hands in 3D.html") == b"<title>3D</title>"
    clip.unlink()
    with pytest.raises(ValueError, match="Missing required"):
        archive(path, "Hands", files)
    assert path.read_bytes() == first
    clip.symlink_to(path)
    with pytest.raises(ValueError, match="Missing required"):
        archive(path, "Hands", files)
    assert path.read_bytes() == first


def test_portable_copy_does_not_claim_a_grid_only_session_has_video(tmp_path):
    with pytest.raises(ValueError, match="needs all featured movies"):
        build(tmp_path)
