"""
Tests for MIME type resolution and multi-modal wrapper selection (src/core/mime.py).

The crash that prompted this file:

    ValueError: Unknown document media type: image/png

happened when a model omitted the ``mime_type`` parameter (defaulting to
``application/octet-stream``).  ``multimodal_wrapper_for`` then picked
``DocumentUrl`` instead of ``ImageUrl``, and pydantic_ai's internal
``_document_format_lookup`` rejected the ``image/png`` it inferred from the
``.png`` in the presigned URL.
"""

import mimetypes
import unittest

from pydantic_ai import AudioUrl, DocumentUrl, ImageUrl, VideoUrl

from src.core.mime import (
    OCTET_STREAM,
    is_text_mime,
    multimodal_wrapper_for,
    resolve_mime_type,
)


class TestResolveMimeType(unittest.TestCase):
    """``resolve_mime_type`` resolves the authoritative media type from the
    file path and the LLM-supplied value."""

    def test_llm_concrete_value_wins(self) -> None:
        self.assertEqual(
            resolve_mime_type("file.png", "image/jpeg"),
            "image/jpeg",
        )

    def test_llmOCTET_STREAM_falls_back_to_key(self) -> None:
        self.assertEqual(
            resolve_mime_type("photo.png", OCTET_STREAM),
            "image/png",
        )

    def test_llm_empty_falls_back_to_key(self) -> None:
        self.assertEqual(
            resolve_mime_type("photo.png", ""),
            "image/png",
        )

    def test_llmOCTET_STREAM_falls_back_to_key_no_extension(self) -> None:
        self.assertEqual(
            resolve_mime_type("uploads/thread-id/file", OCTET_STREAM),
            OCTET_STREAM,
        )

    def test_llm_empty_falls_back_to_key_no_extension(self) -> None:
        self.assertEqual(
            resolve_mime_type("uploads/thread-id/file", ""),
            OCTET_STREAM,
        )

    def test_png_from_key_path(self) -> None:
        self.assertEqual(
            resolve_mime_type(
                "uploads/thread123/already-cloned.png", OCTET_STREAM
            ),
            "image/png",
        )

    def test_jpg_from_key_path(self) -> None:
        self.assertEqual(
            resolve_mime_type("photo.jpg", OCTET_STREAM),
            "image/jpeg",
        )

    def test_mp3_from_key_path(self) -> None:
        self.assertEqual(
            resolve_mime_type("audio.mp3", OCTET_STREAM),
            "audio/mpeg",
        )

    def test_mp4_from_key_path(self) -> None:
        self.assertEqual(
            resolve_mime_type("video.mp4", OCTET_STREAM),
            "video/mp4",
        )

    def test_pdf_from_key_path(self) -> None:
        self.assertEqual(
            resolve_mime_type("doc.pdf", OCTET_STREAM),
            "application/pdf",
        )

    def test_unknown_extension_falls_back_toOCTET_STREAM(self) -> None:
        if mimetypes.guess_type("file.xyz")[0] is not None:
            self.skipTest("mimetypes unexpectedly recognises .xyz")
        self.assertEqual(
            resolve_mime_type("file.xyz", OCTET_STREAM),
            OCTET_STREAM,
        )


class TestMultimodalWrapperFor(unittest.TestCase):
    """``multimodal_wrapper_for`` picks the correct multi-modal wrapper and
    passes ``media_type`` explicitly so pydantic_ai never re-infers from the URL."""

    def test_image_returns_ImageUrl(self) -> None:
        wrapper = multimodal_wrapper_for("https://s3.example.com/photo.png", "image/png")
        self.assertIsInstance(wrapper, ImageUrl)
        self.assertEqual(wrapper.media_type, "image/png")

    def test_audio_returns_AudioUrl(self) -> None:
        wrapper = multimodal_wrapper_for("https://s3.example.com/audio.mp3", "audio/mpeg")
        self.assertIsInstance(wrapper, AudioUrl)
        self.assertEqual(wrapper.media_type, "audio/mpeg")

    def test_video_returns_VideoUrl(self) -> None:
        wrapper = multimodal_wrapper_for("https://s3.example.com/video.mp4", "video/mp4")
        self.assertIsInstance(wrapper, VideoUrl)
        self.assertEqual(wrapper.media_type, "video/mp4")

    def test_document_returns_DocumentUrl(self) -> None:
        wrapper = multimodal_wrapper_for("https://s3.example.com/doc.pdf", "application/pdf")
        self.assertIsInstance(wrapper, DocumentUrl)
        self.assertEqual(wrapper.media_type, "application/pdf")

    def testOCTET_STREAM_returns_DocumentUrl(self) -> None:
        wrapper = multimodal_wrapper_for(
            "https://s3.example.com/file.bin", "application/octet-stream"
        )
        self.assertIsInstance(wrapper, DocumentUrl)
        self.assertEqual(wrapper.media_type, "application/octet-stream")


class TestImageUrlFormat(unittest.TestCase):
    """Regression: ``ImageUrl.format`` for ``image/png`` must not raise.
    This was the original crash path — pydantic_ai's ``_document_format_lookup``
    rejected ``image/png`` because it's not a document format."""

    def test_image_png_format_does_not_raise(self) -> None:
        img = ImageUrl(url="https://s3.example.com/photo.png", media_type="image/png")
        fmt = img.format
        self.assertIsNotNone(fmt)


class TestDocumentUrlFormat(unittest.TestCase):
    """Defensive: passing ``image/png`` to ``DocumentUrl`` should still raise
    (it is not a document format).  This confirms our fix avoids that path
    rather than making it safe."""

    def test_document_url_with_image_type_raises(self) -> None:
        doc = DocumentUrl(
            url="https://s3.example.com/photo.png", media_type="image/png"
        )
        with self.assertRaises(ValueError):
            _ = doc.format


class TestIsTextMime(unittest.TestCase):
    """``is_text_mime`` decides whether we read a file ourselves instead of
    handing the model provider a URL to fetch. Getting a *false negative*
    here reintroduces the provider-fetch 403; a *false positive* dumps
    binary into the conversation."""

    def test_text_family_and_text_bearing_application_types(self) -> None:
        for mime_type in (
            "text/plain",
            "text/csv",
            "text/markdown",
            "text/plain; charset=windows-1251",
            "TEXT/PLAIN",
            "application/json",
            "application/yaml",
            "application/x-ndjson",
            "application/sql",
            "application/vnd.api+json",
            "application/atom+xml",
        ):
            with self.subTest(mime_type=mime_type):
                self.assertTrue(is_text_mime(mime_type))

    def test_binary_and_renderable_media_are_not_text(self) -> None:
        for mime_type in (
            "",
            OCTET_STREAM,
            "application/pdf",
            "image/png",
            "audio/mpeg",
            "video/mp4",
            # Markup, but a user uploading an SVG wants it described.
            "image/svg+xml",
            "application/vnd.openxmlformats-officedocument"
            ".wordprocessingml.document",
        ):
            with self.subTest(mime_type=mime_type):
                self.assertFalse(is_text_mime(mime_type))


class TestTextExtensionFallback(unittest.TestCase):
    """``mimetypes`` has no entry for several everyday text extensions, so
    they used to resolve to octet-stream — which ``DocumentUrl`` rejects
    outright with "Unknown document media type"."""

    def test_everyday_text_extensions_resolve_to_something_we_read_inline(
        self,
    ) -> None:
        """Asserts the *property that matters* (`is_text_mime`) rather than an
        exact string: `mimetypes` is seeded from the OS, so `.sql` is
        `application/x-sql` on macOS and unknown elsewhere."""
        for path in (
            "uploads/t/readme.md",
            "uploads/t/config.yaml",
            "uploads/t/config.yml",
            "uploads/t/pyproject.toml",
            "uploads/t/query.sql",
            "uploads/t/events.jsonl",
            "uploads/t/notes.txt",
            "uploads/t/data.csv",
            "uploads/t/subs.srt",
            "uploads/t/deploy.sh",
        ):
            with self.subTest(path=path):
                resolved = resolve_mime_type(path, OCTET_STREAM)
                self.assertNotEqual(resolved, OCTET_STREAM)
                self.assertTrue(is_text_mime(resolved), resolved)

    def test_unknown_binary_extension_still_falls_back_to_octet_stream(self) -> None:
        self.assertEqual(
            resolve_mime_type("uploads/t/blob.xyzzy", OCTET_STREAM),
            OCTET_STREAM,
        )


if __name__ == "__main__":
    unittest.main()
