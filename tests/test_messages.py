import unittest
from unittest.mock import patch, AsyncMock

from src.core.messages import (
    extract_last_user_message,
    process_attachments,
)

from file_rows import prefix_file_rows


def setUpModule():
    global _create_file_row, _stop_file_rows
    _create_file_row, _stop_file_rows = prefix_file_rows()


def tearDownModule():
    _stop_file_rows()


class TestExtractLastUserMessage(unittest.TestCase):
    def test_extract_last_user_message_empty(self):
        self.assertEqual(extract_last_user_message([]), "")

    def test_extract_last_user_message_no_user_role(self):
        messages = [{"role": "assistant", "content": "Hello"}]
        self.assertEqual(extract_last_user_message(messages), "")

    def test_extract_last_user_message_string_content(self):
        messages = [
            {"role": "user", "content": "First message"},
            {"role": "user", "content": "Second message"},
        ]
        self.assertEqual(
            extract_last_user_message(messages),
            "Second message",
        )

    def test_extract_last_user_message_with_parts_no_files(self):
        messages = [
            {
                "role": "user",
                "content": {
                    "parts": [
                        {"type": "text", "text": "Part one"},
                        {"type": "text", "text": "Part two"},
                    ]
                },
            }
        ]
        self.assertEqual(
            extract_last_user_message(messages),
            "Part one\nPart two",
        )

    def test_extract_last_user_message_with_files(self):
        messages = [
            {
                "role": "user",
                "content": {
                    "parts": [
                        {"type": "text", "text": "Look at this"},
                        {"type": "file", "url": "http://example.com/file.pdf"},
                    ]
                },
            }
        ]
        self.assertEqual(
            extract_last_user_message(messages),
            "Look at this",
        )

    def test_extract_last_user_message_with_attachment_marker(self):
        messages = [
            {
                "role": "user",
                "content": {
                    "parts": [
                        {"type": "text", "text": "Already processed"},
                        {"_attachment": {"s3Path": "path"}},
                    ]
                },
            }
        ]
        self.assertEqual(
            extract_last_user_message(messages),
            "Already processed",
        )

    def test_extract_last_user_message_skips_assistant_finds_last_user(self):
        messages = [
            {"role": "user", "content": "User one"},
            {
                "role": "user",
                "content": {
                    "parts": [
                        {"type": "text", "text": "User two"},
                        {"type": "file", "url": "..."},
                    ]
                },
            },
            {"role": "assistant", "content": "Assistant reply"},
        ]
        self.assertEqual(extract_last_user_message(messages), "User two")


class TestProcessAttachments(unittest.IsolatedAsyncioTestCase):
    @patch("src.core.messages.clone_file_to_storage", new_callable=AsyncMock)
    async def test_process_attachments(self, mock_clone):
        # Mock S3 return value
        mock_clone.return_value = "uploads/thread123/mock-uuid-file.pdf"

        thread_id = "thread123"
        input_messages = [
            {
                "role": "user",
                "content": {
                    "parts": [
                        {"type": "text", "text": "Can you summarize this file?"},
                        {
                            "type": "file",
                            "url": "https://example.com/test.pdf",
                            "mimeType": "application/pdf",
                        },
                    ]
                },
            },
            {
                "role": "user",
                "content": {
                    "parts": [
                        {"type": "text", "text": "And this one?"},
                        {
                            "type": "file",
                            "s3Key": "uploads/thread123/already-cloned.png",
                            "mimeType": "image/png",
                        },
                    ]
                },
            },
            {"role": "user", "content": "Just a text message"},
        ]

        output_messages = await process_attachments(input_messages, thread_id)

        # Assertions
        mock_clone.assert_called_once_with("https://example.com/test.pdf", "application/pdf")

        expected_output = [
            {
                "role": "user",
                "content": {
                    "parts": [
                        {"type": "text", "text": "Can you summarize this file?"},
                        {
                            "type": "text",
                            "text": "[ATTACHMENT: uploads/thread123/mock-uuid-file.pdf (application/pdf) — use the retrieve_attachment tool to access this file]",
                            "_attachment": {
                                "s3Path": "uploads/thread123/mock-uuid-file.pdf",
                                "mimeType": "application/pdf",
                            },
                        },
                    ]
                },
            },
            {
                "role": "user",
                "content": {
                    "parts": [
                        {"type": "text", "text": "And this one?"},
                        {
                            "type": "text",
                            "text": "[ATTACHMENT: uploads/thread123/already-cloned.png (image/png) — use the retrieve_attachment tool to access this file]",
                            "_attachment": {
                                "s3Path": "uploads/thread123/already-cloned.png",
                                "mimeType": "image/png",
                            },
                        },
                    ]
                },
            },
            {"role": "user", "content": "Just a text message"},
        ]

        self.assertEqual(output_messages, expected_output)



if __name__ == "__main__":
    unittest.main()
