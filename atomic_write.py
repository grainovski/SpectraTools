"""Write a file complete or not at all."""

import os
from pathlib import Path


def write_atomically(path, write):
    """write(tmp_path), then rename onto `path`; the temporary file is
    removed if anything fails, so `path` is either complete or untouched.
    Returns the size in bytes. A link is followed: its target is replaced,
    not the link."""
    path = Path(os.path.realpath(path))
    tmp = path.with_name(path.name + ".partial")
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return path.stat().st_size
