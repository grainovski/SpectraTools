import numpy as np


class ParseError(Exception):
    """Raised when a file contains no parseable histogram data."""


def _bucket_channel_count(n: int) -> int:
    size = 4096
    while size < n:
        size *= 2
    return size


def load_histogram(path: str) -> np.ndarray:
    values = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    values.append(int(stripped))
                except ValueError:
                    continue
    except UnicodeDecodeError as exc:
        raise ParseError(f"File is not valid UTF-8 text: {path}") from exc

    if not values:
        raise ParseError(f"No histogram data found in file: {path}")

    channel_count = _bucket_channel_count(len(values))
    data = np.zeros(channel_count, dtype=np.int64)
    try:
        data[: len(values)] = values
    except OverflowError as exc:
        raise ParseError(f"File contains an out-of-range integer value: {path}") from exc
    return data


def save_histogram(path: str, data) -> None:
    """Writes `data` as one integer count per line -- the exact inverse
    of load_histogram (which ignores blank lines and pads to the next
    bucket size on read; re-loading a saved file naturally re-pads)."""
    # A float spectrum (a matrix cut, or an Add/Subtract/Multiply result
    # since 7.1.0, which no longer rounds) is rounded to the nearest
    # integer HERE, at write time, because this format holds integers
    # only: load_histogram reads each line with int() and silently SKIPS
    # any line that is not one, so writing "2.5" would drop the channel
    # and shift every later one. Rounded (half to even) rather than the
    # old bare int(value), which truncated toward zero and so biased every
    # saved float spectrum low (2.7 -> 2, and -0.6 -> 0 rather than -1).
    data = np.asarray(data)
    if not np.issubdtype(data.dtype, np.integer):
        with np.errstate(invalid="raise"):
            try:
                data = np.round(data.astype(np.float64)).astype(np.int64)
            except FloatingPointError as exc:
                raise ValueError("A channel value is out of range for a text file.") from exc
    with open(path, "w") as f:
        for value in data:
            f.write(f"{int(value)}\n")
