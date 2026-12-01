import unittest

from src.core.download_filename import attachment_disposition, inline_disposition


class TestDisposition(unittest.TestCase):
    def test_ascii_name_emits_both_parameters(self) -> None:
        self.assertEqual(
            attachment_disposition("report-v2.docx"),
            "attachment; filename=\"report-v2.docx\"; filename*=UTF-8''report-v2.docx",
        )

    def test_non_ascii_name_is_percent_encoded_with_a_fallback(self) -> None:
        self.assertEqual(
            attachment_disposition("Отчёт-v1.docx", "v1.docx"),
            "attachment; filename=\"v1.docx\"; "
            "filename*=UTF-8''%D0%9E%D1%82%D1%87%D1%91%D1%82-v1.docx",
        )

    def test_partly_non_ascii_name_keeps_its_ascii_part(self) -> None:
        self.assertEqual(
            attachment_disposition("Отчёт report-v1.docx"),
            "attachment; filename=\"report-v1.docx\"; "
            "filename*=UTF-8''%D0%9E%D1%82%D1%87%D1%91%D1%82%20report-v1.docx",
        )

    def test_quote_breaking_characters_are_stripped_from_the_ascii_name(self) -> None:
        self.assertEqual(
            attachment_disposition('re"po\\rt.docx'),
            "attachment; filename=\"report.docx\"; filename*=UTF-8''re%22po%5Crt.docx",
        )

    def test_rfc_5987_exclusions_are_escaped(self) -> None:
        self.assertEqual(
            attachment_disposition("a'b(c)d*e.docx"),
            "attachment; filename=\"a'b(c)d*e.docx\"; "
            "filename*=UTF-8''a%27b%28c%29d%2Ae.docx",
        )

    def test_inline_disposition(self) -> None:
        self.assertTrue(inline_disposition("a.png").startswith("inline; filename=\"a.png\""))


if __name__ == "__main__":
    unittest.main()
