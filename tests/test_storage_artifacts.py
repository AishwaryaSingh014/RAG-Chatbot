"""Tier 1: content-addressed storage. No database, no model, no network.

Two of these are regression tests for specific POC defects and are named for them:
`test_resolves_absolute_paths_independent_of_cwd` (relative paths resolved against
the process CWD) and `test_rejects_paths_that_escape_the_root` (unsanitised
attachment filenames joined onto an output directory).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from graph_rag.storage import artifacts
from graph_rag.storage.hashing import (
    is_valid_sha256,
    sha256_bytes,
    sha256_of_file,
    sha256_stream,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


@pytest.fixture()
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ARTIFACT_ROOT at a temp dir for the duration of one test.

    Patching the settings module attribute rather than os.environ, because
    settings.py reads the environment once at import.
    """
    target = tmp_path / "artifacts"
    monkeypatch.setattr("graph_rag.config.settings.ARTIFACT_ROOT", str(target))
    return artifacts.ensure_root()


# --- hashing ----------------------------------------------------------------


def test_sha256_stream_hashes_and_writes_in_a_single_pass(tmp_path: Path) -> None:
    blocks = [b"hello ", b"world"]
    out = tmp_path / "out.bin"
    with out.open("wb") as handle:
        digest, size = sha256_stream(iter(blocks), handle)

    assert digest == sha256_bytes(b"hello world")
    assert size == 11
    assert out.read_bytes() == b"hello world"
    assert sha256_of_file(out) == digest


def test_sha256_stream_raises_as_soon_as_the_limit_is_exceeded(tmp_path: Path) -> None:
    """The check must fire mid-stream, not after the whole body is on disk --
    otherwise a 5 GB upload is fully written before being rejected.
    """
    consumed: list[int] = []

    def blocks():
        for index in range(100):
            consumed.append(index)
            yield b"x" * 10

    out = tmp_path / "out.bin"
    with out.open("wb") as handle, pytest.raises(ValueError, match="exceeded 25 bytes"):
        sha256_stream(blocks(), handle, max_bytes=25)

    # Stopped on the third 10-byte block (total 30 > 25), not after all 100.
    assert len(consumed) == 3


def test_is_valid_sha256_rejects_uppercase_and_wrong_lengths() -> None:
    assert is_valid_sha256(SHA_A)
    assert not is_valid_sha256(SHA_A.upper())
    assert not is_valid_sha256("abc")
    assert not is_valid_sha256("g" * 64)
    assert not is_valid_sha256("")


# --- path algebra -----------------------------------------------------------


def test_ensure_root_creates_the_tree_and_is_idempotent(root: Path) -> None:
    for name in ("originals", "parsed", "tmp"):
        assert (root / name).is_dir()
    assert artifacts.ensure_root() == root  # second call must not raise


def test_paths_are_sharded_by_the_first_two_hex_characters(root: Path) -> None:
    assert artifacts.original_dir(SHA_A) == root / "originals" / "aa" / SHA_A
    assert artifacts.parsed_dir(SHA_A) == root / "parsed" / "aa" / SHA_A
    assert artifacts.images_dir(SHA_A) == root / "parsed" / "aa" / SHA_A / "images"


def test_path_helpers_reject_a_non_sha_key(root: Path) -> None:
    """A path component built from data gets validated. This is the only component
    we build from data at all.
    """
    for bad in ("../../etc", "not-a-hash", SHA_A.upper(), ""):
        with pytest.raises(artifacts.StorageError):
            artifacts.parsed_dir(bad)


def test_resolves_absolute_paths_independent_of_cwd(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The POC's silent-404 bug: it stored `extracted_data/...` and resolved it
    against the process CWD, so a script run from elsewhere found nothing.
    """
    target = artifacts.parsed_dir(SHA_A) / artifacts.CONTENT_MD_NAME
    artifacts.write_text(target, "# hello")
    rel_path = artifacts.rel(target)

    assert not Path(rel_path).is_absolute()
    from_here = artifacts.absolute(rel_path)

    monkeypatch.chdir("/")
    from_root = artifacts.absolute(rel_path)

    assert from_here == from_root == target
    assert artifacts.read_text(rel_path) == "# hello"


def test_rejects_paths_that_escape_the_root(root: Path) -> None:
    """The POC did `os.path.join(output_dir, part.get_filename())` on an .eml
    attachment header with no sanitisation at all.
    """
    for escape in (
        "../../etc/passwd",
        "parsed/../../etc/passwd",
        "/etc/passwd",
        "",
    ):
        with pytest.raises(artifacts.StorageError):
            artifacts.absolute(escape)


def test_rejects_a_symlink_that_points_outside_the_root(root: Path) -> None:
    """The lexical `..` check is not enough on its own; containment is re-checked
    after resolving so a symlink cannot be used as the escape hatch.
    """
    outside = root.parent / "outside.txt"
    outside.write_text("secret")
    link = root / "parsed" / "sneaky"
    link.symlink_to(outside)

    with pytest.raises(artifacts.StorageError):
        artifacts.absolute("parsed/sneaky")


def test_rel_rejects_a_path_outside_the_root(root: Path) -> None:
    with pytest.raises(artifacts.StorageError):
        artifacts.rel(root.parent / "elsewhere.txt")


# --- atomic writes ----------------------------------------------------------


def test_atomic_write_leaves_no_part_file_behind(root: Path) -> None:
    target = artifacts.parsed_dir(SHA_A) / artifacts.CONTENT_MD_NAME
    artifacts.write_text(target, "content")

    assert target.read_text() == "content"
    assert list(target.parent.glob("*.part")) == []


def test_a_failed_write_removes_the_part_file_and_never_creates_the_target(
    root: Path,
) -> None:
    """The POC wrote straight to the destination, so a crash mid-write left a
    truncated content.md that its os.path.exists() check then treated as done.
    """
    target = artifacts.parsed_dir(SHA_A) / artifacts.CONTENT_MD_NAME

    def explode(handle):
        handle.write(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        artifacts._atomic_write(target, explode)

    assert not target.exists()
    assert list(target.parent.glob("*.part")) == []


def test_write_text_overwrites_atomically(root: Path) -> None:
    target = artifacts.parsed_dir(SHA_A) / artifacts.CONTENT_MD_NAME
    artifacts.write_text(target, "first")
    artifacts.write_text(target, "second")
    assert target.read_text() == "second"


# --- temp scratch -----------------------------------------------------------


def test_temp_paths_live_under_the_root_so_the_rename_is_atomic(root: Path) -> None:
    """Same filesystem as `originals/`, which is what makes os.replace atomic.
    A path under /tmp would be a cross-device move on many setups.
    """
    temp = artifacts.new_temp_path()
    assert temp.parent == root / "tmp"
    assert artifacts.new_temp_path() != temp


def test_job_tmp_is_removed_even_when_the_body_raises(root: Path) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with artifacts.job_tmp(42) as scratch:
            (scratch / "work.bin").write_bytes(b"x")
            captured = scratch
            raise RuntimeError("boom")
    assert not captured.exists()


# --- committing an upload ---------------------------------------------------


def test_commit_original_moves_the_temp_file_and_returns_a_relative_path(
    root: Path,
) -> None:
    temp = artifacts.new_temp_path()
    temp.write_bytes(b"pdf bytes")
    sha = sha256_bytes(b"pdf bytes")

    rel_path = artifacts.commit_original(temp, sha, "report.pdf")

    assert rel_path == f"originals/{sha[:2]}/{sha}/original.pdf"
    assert not temp.exists()
    assert artifacts.absolute(rel_path).read_bytes() == b"pdf bytes"


def test_commit_original_dedupes_identical_bytes_from_different_filenames(
    root: Path,
) -> None:
    """The exact collision the POC got wrong, from the other direction. Its storage
    key was the *filename*, so two different files named report.pdf collided. Here
    the key is the content, so two identically-named-but-different files do not --
    and two identical files with different names share one blob.
    """
    sha = sha256_bytes(b"same content")

    first = artifacts.new_temp_path()
    first.write_bytes(b"same content")
    path_a = artifacts.commit_original(first, sha, "quarterly.pdf")

    second = artifacts.new_temp_path()
    second.write_bytes(b"same content")
    path_b = artifacts.commit_original(second, sha, "totally-different-name.pdf")

    assert path_a == path_b
    assert not second.exists()  # the redundant temp file was cleaned up


def test_two_different_files_with_the_same_name_do_not_collide(root: Path) -> None:
    """The POC's report.pdf bug: the second document's text_path pointed at the
    first document's content.
    """
    sha_one = sha256_bytes(b"version one")
    sha_two = sha256_bytes(b"version two")

    temp_one = artifacts.new_temp_path()
    temp_one.write_bytes(b"version one")
    path_one = artifacts.commit_original(temp_one, sha_one, "report.pdf")

    temp_two = artifacts.new_temp_path()
    temp_two.write_bytes(b"version two")
    path_two = artifacts.commit_original(temp_two, sha_two, "report.pdf")

    assert path_one != path_two
    assert artifacts.absolute(path_one).read_bytes() == b"version one"
    assert artifacts.absolute(path_two).read_bytes() == b"version two"


def test_stored_originals_are_read_only(root: Path) -> None:
    temp = artifacts.new_temp_path()
    temp.write_bytes(b"immutable")
    sha = sha256_bytes(b"immutable")
    stored = artifacts.absolute(artifacts.commit_original(temp, sha, "x.pdf"))

    assert stored.stat().st_mode & 0o222 == 0, "an original must not be writable"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("report.pdf", ".pdf"),
        ("REPORT.PDF", ".pdf"),
        ("archive.tar.gz", ".gz"),
        ("no-extension", ""),
        ("weird.name-with-dash", ""),  # non-alphanumeric suffix -> dropped
        ("x." + "a" * 20, ""),  # implausibly long -> dropped
        ("../../etc/passwd", ""),
        ("evil.sh;rm -rf /", ""),
        ("", ""),
    ],
)
def test_suffix_sanitisation(filename: str, expected: str) -> None:
    assert artifacts._safe_suffix(filename) == expected


def test_a_traversal_filename_cannot_place_the_blob_outside_the_root(
    root: Path,
) -> None:
    """A crafted name reaches storage only as an extension; the sha is the path."""
    temp = artifacts.new_temp_path()
    temp.write_bytes(b"payload")
    sha = sha256_bytes(b"payload")

    rel_path = artifacts.commit_original(temp, sha, "../../../../etc/cron.d/evil.pdf")

    stored = artifacts.absolute(rel_path)
    assert root.resolve() in stored.parents
    assert stored.name == "original.pdf"


def test_delete_document_artifacts_removes_read_only_originals(root: Path) -> None:
    temp = artifacts.new_temp_path()
    temp.write_bytes(b"bytes")
    sha = sha256_bytes(b"bytes")
    artifacts.commit_original(temp, sha, "a.pdf")
    artifacts.write_text(artifacts.parsed_dir(sha) / artifacts.CONTENT_MD_NAME, "# md")

    artifacts.delete_document_artifacts(sha)

    assert not artifacts.original_dir(sha).exists()
    assert not artifacts.parsed_dir(sha).exists()


def test_delete_document_artifacts_tolerates_a_missing_document(root: Path) -> None:
    artifacts.delete_document_artifacts(SHA_B)  # must not raise
