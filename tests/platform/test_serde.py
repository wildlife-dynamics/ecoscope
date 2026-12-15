import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ecoscope.platform import serde
from ecoscope.platform.serde import (
    _get_path,
    _gs_url_to_https_url,
    _my_content_type,
    _persist_bytes,
    _persist_stream,
    _persist_text,
    _read_path_if_file_exists,
)


def test_persist_text(tmp_path):
    text = "<div>map</div>"
    root_path = str(tmp_path / "test")
    filename = "map.html"
    dst = _persist_text(text, root_path, filename)
    with open(dst) as f:
        assert f.read() == text
    assert dst == os.path.join(root_path, filename)


def test_gs_url_to_https_url():
    gs_url = "gs://bucket/path/to/file"
    https_url = "https://storage.googleapis.com/bucket/path/to/file"
    assert _gs_url_to_https_url(gs_url) == https_url


def test_my_content_type_html() -> None:
    assert _my_content_type("foo.html") == ("text/html", None)


def test_persist_bytes_round_trip(tmp_path) -> None:
    data = b"binary-payload"
    root_path = str(tmp_path / "out")
    dst = _persist_bytes(data, root_path, "x.bin")

    with open(dst, "rb") as f:
        assert f.read() == data
    assert dst == os.path.join(root_path, "x.bin")


def test_persist_text_failure_when_target_is_dir(tmp_path) -> None:
    root_path = str(tmp_path / "rooted")
    os.makedirs(os.path.join(root_path, "name.txt"))

    with pytest.raises(ValueError, match="Failed to write text"):
        _persist_text("hi", root_path, "name.txt")


def test_persist_bytes_failure_when_target_is_dir(tmp_path) -> None:
    root_path = str(tmp_path / "rooted")
    os.makedirs(os.path.join(root_path, "name.bin"))

    with pytest.raises(ValueError, match="Failed to write bytes"):
        _persist_bytes(b"data", root_path, "name.bin")


def test_get_path_unsupported_scheme_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported scheme"):
        _get_path("s3://bucket/path", "x.txt")


def test_read_path_if_file_exists_none_when_absent(tmp_path) -> None:
    assert _read_path_if_file_exists(str(tmp_path / "root"), "nope.txt") is None


def test_read_path_if_file_exists_matches_persist_text_return(tmp_path) -> None:
    root_path = str(tmp_path / "root")
    dst = _persist_text("hi", root_path, "name.txt")

    assert _read_path_if_file_exists(root_path, "name.txt") == dst


def test_read_path_if_file_exists_none_when_target_is_dir(tmp_path) -> None:
    # Pins `is_file()` over `exists()`. Pairs with
    # `test_persist_text_failure_when_target_is_dir`: a directory must not read as
    # an existing file, so a content-addressed write still raises rather than
    # silently skipping.
    root_path = str(tmp_path / "root")
    os.makedirs(os.path.join(root_path, "name.txt"))

    assert _read_path_if_file_exists(root_path, "name.txt") is None


def test_read_path_if_file_exists_none_for_zero_byte_file(tmp_path) -> None:
    # A zero-length local file is the usual artifact of a crash mid-write, since
    # local writes truncate before they write. Treat it as absent so the next run
    # repairs it. GCS uploads are atomic, so the guard is local-only.
    root_path = str(tmp_path / "root")
    _persist_text("", root_path, "empty.txt")

    assert _read_path_if_file_exists(root_path, "empty.txt") is None


def test_read_path_if_file_exists_creates_missing_root_dir(tmp_path) -> None:
    # Documents an inherited side effect of `_get_path`, not a desired one.
    root_path = tmp_path / "created-by-probe"
    assert _read_path_if_file_exists(str(root_path), "x.txt") is None
    assert root_path.is_dir()


def test_read_path_if_file_exists_unsupported_scheme_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported scheme"):
        _read_path_if_file_exists("s3://bucket/path", "x.txt")


def test_read_path_if_file_exists_is_scheme_agnostic(monkeypatch) -> None:
    """Cover the non-local branch without needing GCS.

    The repo has no GS mocking anywhere, so this pins our logic (probe the write
    path, never stat a non-local one) rather than cloudpathlib's.
    """

    class FakeCloudPath:
        def is_file(self):
            return True

    read_path = "https://storage.googleapis.com/bucket/dir/x.txt"
    monkeypatch.setattr(serde, "_get_path", lambda root, name: (FakeCloudPath(), read_path))

    # Not a local `Path`, so the zero-byte guard must not try to stat it.
    assert _read_path_if_file_exists("gs://bucket/dir", "x.txt") == read_path


def test_persist_text_always_overwrites(tmp_path) -> None:
    # `_persist_*` must stay unconditional overwrites: skipping is a task-layer
    # policy that only applies to content-addressed names.
    root_path = str(tmp_path / "root")
    _persist_text("first", root_path, "name.txt")
    dst = _persist_text("second", root_path, "name.txt")

    with open(dst) as f:
        assert f.read() == "second"


def test_persist_bytes_always_overwrites(tmp_path) -> None:
    root_path = str(tmp_path / "root")
    _persist_bytes(b"first", root_path, "name.bin")
    dst = _persist_bytes(b"second", root_path, "name.bin")

    with open(dst, "rb") as f:
        assert f.read() == b"second"


def test_persist_stream_text_matches_persist_text(tmp_path) -> None:
    root = str(tmp_path / "out")
    a = _persist_text("é,1\nb,2\n", root, "a.csv")
    b = _persist_stream(root, "b.csv", lambda f: f.write("é,1\nb,2\n"), binary=False)
    assert Path(a).read_bytes() == Path(b).read_bytes()
    assert b == os.path.join(root, "b.csv")


def test_persist_stream_bytes(tmp_path) -> None:
    dst = _persist_stream(str(tmp_path), "x.bin", lambda f: f.write(b"\x00\x01"), binary=True)
    assert Path(dst).read_bytes() == b"\x00\x01"


def test_persist_stream_overwrites(tmp_path) -> None:
    _persist_stream(str(tmp_path), "x.bin", lambda f: f.write(b"old-longer"), binary=True)
    dst = _persist_stream(str(tmp_path), "x.bin", lambda f: f.write(b"new"), binary=True)
    assert Path(dst).read_bytes() == b"new"


def test_persist_stream_nested_filename(tmp_path) -> None:
    os.makedirs(tmp_path / "sub")
    dst = _persist_stream(str(tmp_path), "sub/x.csv", lambda f: f.write("a,1\n"), binary=False)
    assert Path(dst).read_text() == "a,1\n"
    assert sorted(p.name for p in (tmp_path / "sub").iterdir()) == ["x.csv"]


def test_persist_stream_failure_leaves_no_file(tmp_path) -> None:
    def boom(f):
        f.write("partial")
        raise RuntimeError("killed")

    with pytest.raises(ValueError, match="Failed to write text") as e:
        _persist_stream(str(tmp_path), "x.csv", boom, binary=False)
    assert isinstance(e.value.__cause__, RuntimeError)
    assert list(tmp_path.iterdir()) == []
    assert _read_path_if_file_exists(str(tmp_path), "x.csv") is None


def test_persist_stream_failure_when_target_is_dir(tmp_path) -> None:
    os.makedirs(tmp_path / "x.bin")
    with pytest.raises(ValueError, match="Failed to write bytes"):
        _persist_stream(str(tmp_path), "x.bin", lambda f: f.write(b"d"), binary=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.bin"]


class _FakeCloudPath:
    """Models cloudpathlib: a write handle uploads on close, even if the writer raised."""

    def __init__(self) -> None:
        self.uploads: list[tuple[str, bytes]] = []

    def open(self, mode: str, encoding: str | None = None, **kwargs):
        fake = self

        class _Handle(io.BytesIO if "b" in mode else io.StringIO):  # type: ignore[misc]
            def close(self) -> None:
                data = self.getvalue()
                fake.uploads.append(("<open>", data if isinstance(data, bytes) else data.encode(encoding or "utf-8")))
                super().close()

        return _Handle()

    def upload_from(self, source, force_overwrite_to_cloud=None):
        assert force_overwrite_to_cloud is True
        self.uploads.append((Path(source).name, Path(source).read_bytes()))
        return self

    def unlink(self, missing_ok: bool = False) -> None:
        raise PermissionError("writer has objectCreator only")


def test_persist_stream_cloud_success(monkeypatch) -> None:
    fake = _FakeCloudPath()
    read_path = "https://storage.googleapis.com/bucket/dir/x.csv"
    monkeypatch.setattr(serde, "_get_path", lambda root, name: (fake, read_path))
    assert _persist_stream("gs://bucket/dir", "x.csv", lambda f: f.write("é,1\n"), binary=False) == read_path
    # The local name keeps the extension, which is what the client guesses the content type from.
    assert fake.uploads == [("x.csv", "é,1\n".encode())]


def test_persist_stream_cloud_nested_filename(monkeypatch) -> None:
    fake = _FakeCloudPath()
    monkeypatch.setattr(serde, "_get_path", lambda root, name: (fake, "https://x"))
    _persist_stream("gs://bucket/dir", "sub/x.csv", lambda f: f.write("a,1\n"), binary=False)
    assert fake.uploads == [("x.csv", b"a,1\n")]


def test_persist_stream_cloud_failure_uploads_nothing(monkeypatch) -> None:
    fake = _FakeCloudPath()
    monkeypatch.setattr(serde, "_get_path", lambda root, name: (fake, "https://x"))

    def boom(f):
        f.write("partial")
        raise RuntimeError("killed")

    with pytest.raises(ValueError, match="Failed to write text"):
        _persist_stream("gs://bucket/dir", "x.csv", boom, binary=False)
    assert fake.uploads == []


@pytest.fixture
def gs_default_auth(monkeypatch):
    """Stub `google.auth.default`, counting calls; an exception in `outcomes` is raised in turn."""
    import google.auth
    from google.auth.credentials import AnonymousCredentials

    calls = []
    outcomes: list[Exception] = []

    def default(*args, **kwargs):
        calls.append(1)
        if outcomes:
            raise outcomes.pop(0)
        return AnonymousCredentials(), "test-project"

    monkeypatch.setattr(google.auth, "default", default)
    serde._gs_client.cache_clear()
    yield calls, outcomes
    serde._gs_client.cache_clear()


def test_get_path_gs_reuses_one_client(gs_default_auth) -> None:
    calls, _ = gs_default_auth

    first, _ = _get_path("gs://bucket/a", "x.json")
    second, _ = _get_path("gs://bucket/b", "y.json")

    from cloudpathlib.gs.gsclient import GSClient

    assert first.client is second.client is GSClient.get_default_client()
    assert calls == [1]


def test_get_path_gs_credentials_error_raises(gs_default_auth) -> None:
    from google.auth.exceptions import DefaultCredentialsError

    _, outcomes = gs_default_auth
    outcomes.append(DefaultCredentialsError("no metadata server"))

    with pytest.raises(DefaultCredentialsError, match="no metadata server"):
        _get_path("gs://bucket/a", "x.json")


def test_get_path_gs_retries_after_failed_lookup(gs_default_auth) -> None:
    from google.auth.exceptions import DefaultCredentialsError

    calls, outcomes = gs_default_auth
    outcomes.append(DefaultCredentialsError("no metadata server"))

    with pytest.raises(DefaultCredentialsError):
        _get_path("gs://bucket/a", "x.json")
    write_path, _ = _get_path("gs://bucket/a", "x.json")

    assert write_path.client is serde._gs_client()
    assert calls == [1, 1]


def test_imports_without_register_at_fork() -> None:
    # Mimic Windows, which has neither; a fresh interpreter keeps the deletion out of this one.
    code = "import os; del os.fork, os.register_at_fork; import ecoscope.platform.serde"
    subprocess.run([sys.executable, "-c", code], check=True)
