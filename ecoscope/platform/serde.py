import functools
import mimetypes
import os
import tempfile
import uuid
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Callable
from urllib.parse import quote, urlparse

if TYPE_CHECKING:
    from cloudpathlib.gs.gsclient import GSClient


def _gs_url_to_https_url(gs_url: str):
    assert gs_url.startswith("gs://")
    https_url = gs_url.replace("gs://", "https://storage.googleapis.com/")
    parts = https_url.split("/")
    encoded_parts = [quote(part, safe="") for part in parts[4:]]
    return "/".join(parts[:4] + encoded_parts)


def _my_content_type(path: str) -> tuple[str | None, str | None]:
    # xref https://cloudpathlib.drivendata.org/stable/other_client_settings/
    return mimetypes.guess_type(path)


@functools.cache
def _gs_client() -> "GSClient":
    """Make cloudpathlib's default GCS client one built once from Application Default Credentials.

    Explicit credentials stop cloudpathlib silently falling back to an anonymous client when the
    lookup fails: `DefaultCredentialsError` raises instead, and isn't cached, so the next call
    looks up again.
    """
    import google.auth
    from cloudpathlib.gs.gsclient import GSClient

    credentials, project = google.auth.default()
    client = GSClient(
        credentials=credentials,
        project=project,
        content_type_method=_my_content_type,
    )
    client.set_as_default_client()
    return client


# A forked child builds its own client rather than share the parent's HTTP session.
# Windows has no fork, nor `os.register_at_fork`.
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_gs_client.cache_clear)


def _get_path(root_path: str, filename: str):
    """Given a root path and a filename, return a 2-tuple of write and read paths.

    Examples:

    ```python
    >>> _get_path("gs://bucket/path/to/dir", "file.txt")
    (GSPath('gs://bucket/path/to/dir/file.txt'), 'https://storage.googleapis.com/bucket/path/to/dir/file.txt')
    >>> _get_path("file:///tmp/ecoscope-workflows/test/dir", "file.txt")
    (PosixPath('/tmp/ecoscope-workflows/test/dir/file.txt'), '/tmp/ecoscope-workflows/test/dir/file.txt')

    ```

    """
    if TYPE_CHECKING:
        from cloudpathlib.gs.gspath import GSPath

        write_path: Path | "GSPath"

    parsed_url = urlparse(root_path)
    match parsed_url.scheme:
        case "file" | "":
            # Handle Windows file URLs properly
            if os.name == "nt":
                local_path = Path(root_path.lstrip("file://"))
            else:
                # Standard file URL or local path
                local_path = Path(parsed_url.path)
            if not local_path.exists():
                local_path.mkdir(parents=True, exist_ok=True)
            write_path = local_path / filename
            read_path = write_path.absolute().as_posix()

        case "gs":
            from cloudpathlib.gs.gspath import GSPath

            _gs_client()
            write_path = GSPath(root_path) / filename
            read_path = _gs_url_to_https_url(write_path.as_uri())
        case _:
            raise ValueError(f"Unsupported scheme for: {root_path}")
    return write_path, read_path


def _read_path_if_file_exists(root_path: str, filename: str) -> str | None:
    """Return the read path for `filename` under `root_path`, if it already exists and is a usable file.

    Returns None when the target is absent, is not a regular file, or is an empty local file.

    Note: as with `_get_path`, resolving a local `root_path` creates the directory
    as a side effect.
    """
    write_path, read_path = _get_path(root_path, filename)
    if not write_path.is_file():
        return None
    if isinstance(write_path, Path) and write_path.stat().st_size == 0:
        return None
    return read_path


def _persist_text(text: str, root_path: str, filename: str) -> str:
    write_path, read_path = _get_path(root_path, filename)

    try:
        write_path.write_text(text, encoding="utf-8")
    except Exception as e:
        raise ValueError(f"Failed to write text to {write_path}") from e

    return read_path


def _persist_bytes(data: bytes, root_path: str, filename: str) -> str:
    write_path, read_path = _get_path(root_path, filename)

    try:
        write_path.write_bytes(data)
    except Exception as e:
        raise ValueError(f"Failed to write bytes to {write_path}") from e

    return read_path


def _persist_stream(root_path: str, filename: str, write: Callable[[IO[Any]], None], *, binary: bool) -> str:
    """Persist whatever `write` writes to the handle it is given; returns the read path.

    The handle is opened like `_persist_text`/`_persist_bytes` open theirs, so the bytes match.
    """
    write_path, read_path = _get_path(root_path, filename)
    mode, encoding, kind = ("wb", None, "bytes") if binary else ("w", "utf-8", "text")

    # A stream can die mid-write, and a partial file at a content-addressed name
    # would be served by the next existence check, so never leave one behind.
    if isinstance(write_path, Path):
        tmp_path = write_path.with_name(f".{write_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with open(tmp_path, mode, encoding=encoding) as f:
                write(f)
            os.replace(tmp_path, write_path)
        except Exception as e:
            tmp_path.unlink(missing_ok=True)
            raise ValueError(f"Failed to write {kind} to {write_path}") from e
    else:
        # A cloud handle uploads on close even if `write` raised, and the writer may not
        # be allowed to delete, so upload only a finished local file. It keeps the base
        # name because the client guesses the content type from the local name.
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_file = Path(tmp_dir) / Path(filename).name
                with open(tmp_file, mode, encoding=encoding) as f:
                    write(f)
                write_path.upload_from(tmp_file, force_overwrite_to_cloud=True)
        except Exception as e:
            raise ValueError(f"Failed to write {kind} to {write_path}") from e

    return read_path
