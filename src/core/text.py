"""Decode user-supplied text files whose encoding nobody declared.

An uploaded `.txt` carries no charset: S3 stores bytes, the filename says
nothing, and the browser that produced it may have been anything. Getting
this wrong is not a subtle failure — a Windows-1252 file decoded as
UTF-8 raises, and decoded with the wrong 8-bit codec turns into mojibake
that the model will then faithfully summarise.

So: honour a BOM if there is one, then try encodings in order of
likelihood, and only mangle characters as a last resort.
"""

from __future__ import annotations

# Order matters. UTF-8 is checked first because it is both the most
# common and the most self-validating (random bytes rarely decode as
# valid UTF-8). cp1252 (Windows Western European) is the usual encoding
# of legacy `.txt` files from English-language Windows.
_ENCODINGS = ("utf-8", "cp1252")

_BOMS = (
    (b"\xef\xbb\xbf", "utf-8-sig"),
    # The plain "utf-16"/"utf-32" codecs read the BOM to pick an endianness
    # and then strip it; the explicit -le/-be codecs would leave a stray
    # U+FEFF at the start of the text.
    (b"\xff\xfe\x00\x00", "utf-32"),
    (b"\x00\x00\xfe\xff", "utf-32"),
    (b"\xff\xfe", "utf-16"),
    (b"\xfe\xff", "utf-16"),
)


def decode_text_bytes(data: bytes) -> str:
    """Best-effort decode of `data` to `str`. Never raises."""
    for bom, encoding in _BOMS:
        if data.startswith(bom):
            return data.decode(encoding, errors="replace")

    for encoding in _ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue

    return data.decode("utf-8", errors="replace")
