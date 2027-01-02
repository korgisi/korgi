"""Stdlib-only text extraction for `.docx` (Office Open XML) attachments."""

from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree as ET

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_TAG_P = f"{_W_NS}p"
_TAG_T = f"{_W_NS}t"
_TAG_TAB = f"{_W_NS}tab"
_TAG_BR = f"{_W_NS}br"
_TAG_CR = f"{_W_NS}cr"
_TAG_TBL = f"{_W_NS}tbl"
_TAG_TR = f"{_W_NS}tr"
_TAG_TC = f"{_W_NS}tc"

_HEADER_RE = re.compile(r"^word/header\d*\.xml$", re.IGNORECASE)
_FOOTER_RE = re.compile(r"^word/footer\d*\.xml$", re.IGNORECASE)
_CHUNK_SIZE = 65_536
DEFAULT_MAX_UNCOMPRESSED_BYTES = 10 * 1024 * 1024


class DocxExtractionError(ValueError):
    """Raised when a DOCX archive is invalid, unsafe, or cannot be parsed."""


def _read_member_bounded(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    remaining_bytes: int,
) -> bytes:
    buf = bytearray()
    with archive.open(info, "r") as stream:
        while True:
            chunk = stream.read(_CHUNK_SIZE)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > remaining_bytes:
                raise DocxExtractionError(
                    "DOCX uncompressed XML content exceeds size limit"
                )
    return bytes(buf)


def _extract_paragraph(elem: ET.Element) -> str:
    parts: list[str] = []
    for node in elem.iter():
        tag = node.tag
        if tag == _TAG_T and node.text:
            parts.append(node.text)
        elif tag == _TAG_TAB:
            parts.append("\t")
        elif tag in (_TAG_BR, _TAG_CR):
            parts.append("\n")
    return "".join(parts).strip()


def _extract_table(tbl: ET.Element) -> list[str]:
    rows: list[str] = []
    for child in tbl:
        if child.tag != _TAG_TR:
            continue
        cells: list[str] = []
        for tc in child:
            if tc.tag != _TAG_TC:
                continue
            cell_lines = _extract_container_lines(tc)
            cells.append(" / ".join(line for line in cell_lines if line))
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def _extract_container_lines(container: ET.Element) -> list[str]:
    lines: list[str] = []
    for child in container:
        if child.tag == _TAG_P:
            text = _extract_paragraph(child)
            if text:
                lines.append(text)
        elif child.tag == _TAG_TBL:
            lines.extend(_extract_table(child))
        elif len(child):
            lines.extend(_extract_container_lines(child))
    return lines


def _extract_xml_lines(xml_bytes: bytes, member_name: str) -> list[str]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise DocxExtractionError(
            f"Malformed XML in {member_name}: {exc}"
        ) from exc
    return _extract_container_lines(root)


def _ordered_part_names(names: list[str]) -> list[str]:
    headers = sorted(name for name in names if _HEADER_RE.match(name))
    footers = sorted(name for name in names if _FOOTER_RE.match(name))
    ordered: list[str] = []
    ordered.extend(headers)
    if "word/document.xml" in names:
        ordered.append("word/document.xml")
    if "word/footnotes.xml" in names:
        ordered.append("word/footnotes.xml")
    ordered.extend(footers)
    return ordered


def extract_docx_text(
    raw: bytes,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
) -> str:
    """Extract plain text from a `.docx` file in reading order.

    Reads headers, body (`word/document.xml`), footnotes, and footers while
    preserving paragraph breaks and table rows (` | ` separated). Enforces a
    cumulative uncompressed byte cap to guard against zip bombs.
    """
    if max_uncompressed_bytes < 1:
        raise ValueError("max_uncompressed_bytes must be positive")
    if not raw:
        raise DocxExtractionError("DOCX file is empty")

    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except (zipfile.BadZipFile, OSError) as exc:
        raise DocxExtractionError(f"Invalid DOCX archive: {exc}") from exc

    with archive:
        names = archive.namelist()
        if "word/document.xml" not in names:
            raise DocxExtractionError("Invalid DOCX: missing word/document.xml")

        ordered_parts = _ordered_part_names(names)
        remaining = max_uncompressed_bytes
        sections: list[str] = []
        for part_name in ordered_parts:
            info = archive.getinfo(part_name)
            xml_bytes = _read_member_bounded(
                archive, info, remaining_bytes=remaining
            )
            remaining -= len(xml_bytes)
            lines = _extract_xml_lines(xml_bytes, part_name)
            if lines:
                sections.append("\n".join(lines))

    return "\n\n".join(sections).strip()
