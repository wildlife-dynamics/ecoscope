import mimetypes
import os
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote, urlparse

if TYPE_CHECKING:
    from cloudpathlib.gs.gsclient import GSClient

# (pid, client): a forked child builds its own rather than share the parent's HTTP session.
_GS_CLIENT: "tuple[int, GSClient] | None" = None


def _gs_url_to_https_url(gs_url: str):
    assert gs_url.startswith("gs://")
    https_url = gs_url.replace("gs://", "https://storage.googleapis.com/")
    parts = https_url.split("/")
    encoded_parts = [quote(part, safe="") for part in parts[4:]]
    return "/".join(parts[:4] + encoded_parts)


def _my_content_type(path: str) -> tuple[str | None, str | None]:
    # xref https://cloudpathlib.drivendata.org/stable/other_client_settings/
    return mimetypes.guess_type(path)


def _gs_client() -> "GSClient":
    """This process's GCS client, built once from Application Default Credentials.

    Passing the credentials explicitly stops cloudpathlib from silently falling back to an
    anonymous client when the lookup fails: the `DefaultCredentialsError` raises instead, and
    the next call looks up again.
    """
    global _GS_CLIENT
    if _GS_CLIENT is None or _GS_CLIENT[0] != os.getpid():
        import google.auth
        from cloudpathlib.gs.gsclient import GSClient

        credentials, project = google.auth.default()
        client = GSClient(credentials=credentials, project=project, content_type_method=_my_content_type)
        client.set_as_default_client()
        _GS_CLIENT = (os.getpid(), client)
    return _GS_CLIENT[1]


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

            write_path = GSPath(root_path, client=_gs_client()) / filename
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
