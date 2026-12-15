import numpy as np


class ParseError(Exception):
    """Raised when a file contains no parseable histogram data."""


def _bucket_channel_count(n: int) -> int:
    size = 4096
    while size < n:
        size *= 2
    return size


def _is_number(token):
    try:
        float(token)
    except ValueError:
        return False
    return True


def load_histogram_with_notes(path: str):
    """(counts, skipped) of the plain-text histogram in `path`.

    One whole count per line; blank lines and comment lines (first
    non-blank character "#", such as TV's own header
    "#:MatrixFormat:4k.txt:1") are ignored, and the counts are padded with
    zeros to 4096 * 2**k channels. A whole count followed by a trailing
    separator ("12," or "12;", as a spreadsheet export writes it) is that
    count. Any other line that is not a number (a column title) is
    skipped, and `skipped` says how many were, so the caller can say so.
    A line that IS a number but not a whole count ("2.5", "1e3"), or that
    holds more than one number (a channel-counts or energy-area table),
    is refused with its line number: skipping it, as the reader did
    before 7.4.3, silently shifted every later channel or left the
    spectrum empty. A UTF-8 byte-order mark at the start (Windows Notepad
    and spreadsheets write one) is not part of the first line.
    """
    values = []
    skipped = 0
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            for n, line in enumerate(f, 1):
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                try:
                    values.append(int(stripped))
                    continue
                except ValueError:
                    pass
                tokens = stripped.replace(",", " ").replace(";", " ").split()
                if len(tokens) == 1:
                    try:
                        values.append(int(tokens[0]))
                        continue
                    except ValueError:
                        pass
                if tokens and all(_is_number(t) for t in tokens):
                    raise ParseError(
                        f"line {n} of {path} is not a whole count: {stripped!r}")
                skipped += 1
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
    return data, skipped


def load_histogram(path: str) -> np.ndarray:
    """The counts of load_histogram_with_notes, without the note."""
    return load_histogram_with_notes(path)[0]


def save_histogram(path: str, data) -> None:
    """Writes `data` as one integer count per line -- the exact inverse
    of load_histogram (which ignores blank lines and pads to the next
    bucket size on read; re-loading a saved file naturally re-pads)."""
    # A float spectrum (a matrix cut, or an Add/Subtract/Multiply result
    # since 7.1.0, which no longer rounds) is rounded to the nearest
    # integer HERE, at write time, because this format holds integers
    # only: load_histogram reads each line with int() and refuses a
    # decimal ("2.5") since 7.4.3 -- before, it silently SKIPPED one,
    # dropping the channel and shifting every later one. Rounded (half to
    # even) rather than the old bare int(value), which truncated toward
    # zero and so biased every saved float spectrum low (2.7 -> 2, and
    # -0.6 -> 0 rather than -1).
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
