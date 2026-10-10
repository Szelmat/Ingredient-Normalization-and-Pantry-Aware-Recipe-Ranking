import sys
from pathlib import Path

import polars as pl
import pytest

# Add project root (parent of tests/) to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import io


@pytest.fixture
def manifest(tmp_path):
    return tmp_path / "MANIFEST.json"


@pytest.mark.parametrize("suffix", [".json", ".parquet"])
def test_write_then_read_roundtrip(tmp_path, manifest, suffix):
    df = pl.DataFrame({"index": [1, 2, 3]})
    path = tmp_path / "samples" / f"sample{suffix}"
    io.write_frame(df, path, manifest)
    assert f"samples/sample{suffix}" in io.load_manifest(manifest)
    assert io.read_frame(path, manifest).equals(df)


def test_write_frame_skips_identical_content(tmp_path, manifest):
    df = pl.DataFrame({"index": [1, 2, 3]})
    path = tmp_path / "sample.json"
    io.write_frame(df, path, manifest)
    mtime = path.stat().st_mtime_ns
    io.write_frame(df, path, manifest)
    assert path.stat().st_mtime_ns == mtime


def test_write_frame_refuses_to_overwrite_different_content(tmp_path, manifest):
    path = tmp_path / "sample.json"
    io.write_frame(pl.DataFrame({"index": [1, 2, 3]}), path, manifest)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        io.write_frame(pl.DataFrame({"index": [4, 5, 6]}), path, manifest)
    assert path.read_bytes() == original


def test_write_frame_refuses_when_deleted_file_was_frozen_differently(tmp_path, manifest):
    path = tmp_path / "sample.json"
    io.write_frame(pl.DataFrame({"index": [1, 2, 3]}), path, manifest)
    path.unlink()
    with pytest.raises(FileExistsError):
        io.write_frame(pl.DataFrame({"index": [4, 5, 6]}), path, manifest)


def test_read_frame_rejects_modified_file(tmp_path, manifest):
    path = tmp_path / "sample.json"
    io.write_frame(pl.DataFrame({"index": [1, 2, 3]}), path, manifest)
    path.write_text("[]")
    with pytest.raises(io.ChecksumError):
        io.read_frame(path, manifest)


def test_read_frame_rejects_unlisted_file(tmp_path, manifest):
    path = tmp_path / "sample.json"
    pl.DataFrame({"index": [1]}).write_json(path)
    with pytest.raises(io.ChecksumError):
        io.read_frame(path, manifest)


def test_write_tex_table(tmp_path):
    path = tmp_path / "table.tex"
    io.write_tex_table(pl.DataFrame({"domain": ["a_b.com"], "share": [12.5]}), path)
    assert r"a\_b.com & 12,5 \\" in path.read_text()
