"""Stdlib-only text extraction for `.docx` (Office Open XML) attachments."""

from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree as ET

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_MC_NS = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_TAG_P = f"{_W_NS}p"
_TAG_T = f"{_W_NS}t"
_TAG_TAB = f"{_W_NS}tab"
_TAG_BR = f"{_W_NS}br"
_TAG_CR = f"{_W_NS}cr"
_TAG_TBL = f"{_W_NS}tbl"
_TAG_TR = f"{_W_NS}tr"
_TAG_TC = f"{_W_NS}tc"
_TAG_MC_FALLBACK = f"{_MC_NS}Fallback"

_HEADER_RE = re.compile(r"^word/header(\d*)\.xml$", re.IGNORECASE)
_FOOTER_RE = re.compile(r"^word/footer(\d*)\.xml$", re.IGNORECASE)
_DTD_DECL_RE = re.compile(rb"<!(?:doctype|entity)\b", re.IGNORECASE)
_CHUNK_SIZE = 65_536
DEFAULT_MAX_UNCOMPRESSED_BYTES = 10 * 1024 * 1024
MAX_HEADER_FOOTER_PARTS = 64
MAX_XML_DEPTH = 256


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


def _extract_paragraph(elem: ET.Element, *, base_depth: int) -> str:
    parts: list[str] = []
    stack: list[tuple[ET.Element, int]] = [(elem, base_depth)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_XML_DEPTH:
            raise DocxExtractionError("DOCX XML nesting exceeds depth limit")
        tag = node.tag
        if tag == _TAG_MC_FALLBACK:
            continue
        if tag == _TAG_T and node.text:
            parts.append(node.text)
        elif tag == _TAG_TAB:
            parts.append("\t")
        elif tag in (_TAG_BR, _TAG_CR):
            parts.append("\n")
        for child in reversed(list(node)):
            stack.append((child, depth + 1))
    return "".join(parts).strip()


def _extract_table(tbl: ET.Element, *, base_depth: int) -> list[str]:
    if base_depth > MAX_XML_DEPTH:
        raise DocxExtractionError("DOCX XML nesting exceeds depth limit")
    rows: list[str] = []
    for child in tbl:
        if child.tag != _TAG_TR:
            continue
        cells: list[str] = []
        for tc in child:
            if tc.tag != _TAG_TC:
                continue
            cell_lines = _extract_container_lines(tc, base_depth=base_depth + 2)
            cells.append(" / ".join(line for line in cell_lines if line))
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def _extract_container_lines(container: ET.Element, *, base_depth: int = 0) -> list[str]:
    lines: list[str] = []
    stack: list[tuple[ET.Element, int]] = [
        (child, base_depth + 1) for child in reversed(list(container))
    ]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_XML_DEPTH:
            raise DocxExtractionError("DOCX XML nesting exceeds depth limit")
        tag = node.tag
        if tag == _TAG_MC_FALLBACK:
            continue
        if tag == _TAG_P:
            text = _extract_paragraph(node, base_depth=depth)
            if text:
                lines.append(text)
        elif tag == _TAG_TBL:
            lines.extend(_extract_table(node, base_depth=depth))
        else:
            children = list(node)
            for child in reversed(children):
                stack.append((child, depth + 1))
    return lines


def _extract_xml_lines(xml_bytes: bytes, member_name: str) -> list[str]:
    if _DTD_DECL_RE.search(xml_bytes):
        raise DocxExtractionError("DOCX XML must not contain DTD declarations")
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise DocxExtractionError(
            f"Malformed XML in {member_name}: {exc}"
        ) from exc
    return _extract_container_lines(root)


def _part_sort_key(pattern: re.Pattern[str], name: str) -> tuple[int, str]:
    match = pattern.match(name)
    digits = match.group(1) if match else ""
    return (int(digits) if digits else 0, name.lower())


def _ordered_part_names(names: list[str]) -> list[str]:
    headers = sorted(
        (name for name in names if _HEADER_RE.match(name)),
        key=lambda name: _part_sort_key(_HEADER_RE, name),
    )[:MAX_HEADER_FOOTER_PARTS]
    footers = sorted(
        (name for name in names if _FOOTER_RE.match(name)),
        key=lambda name: _part_sort_key(_FOOTER_RE, name),
    )[:MAX_HEADER_FOOTER_PARTS]
    ordered: list[str] = []
    ordered.extend(headers)
    if "word/document.xml" in names:
        ordered.append("word/document.xml")
    if "word/footnotes.xml" in names:
        ordered.append("word/footnotes.xml")
    if "word/endnotes.xml" in names:
        ordered.append("word/endnotes.xml")
    ordered.extend(footers)
    return ordered


def extract_docx_text(
    raw: bytes,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
) -> str:
    """Extract plain text from a `.docx` file in reading order.

    Reads headers, body (`word/document.xml`), footnotes, endnotes, and
    footers while preserving paragraph breaks and table rows (` | ` separated).
    Skips `<mc:Fallback>` duplicate blocks, rejects DTD declarations, and
    enforces cumulative uncompressed byte, part-count, and XML-depth caps.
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
