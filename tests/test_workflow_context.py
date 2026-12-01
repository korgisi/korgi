import unittest
from types import SimpleNamespace

from src.workflow.context import build_chat_instructions


class TestBuildChatInstructions(unittest.TestCase):
    def test_instructions_include_date_and_response_task(self):
        instructions = build_chat_instructions(today="23 November 2026")
        self.assertIn("Today's date:\n23 November 2026", instructions)
        self.assertIn("Response task:", instructions)
        self.assertNotIn("Persona:", instructions)
        self.assertNotIn("User memory:", instructions)

    def test_default_today_is_rendered(self):
        instructions = build_chat_instructions()
        self.assertIn("Today's date:", instructions)
        self.assertIn("Response task:", instructions)

    def test_persona_and_memories_are_included_when_present(self):
        instructions = build_chat_instructions(
            today="1 December 2026",
            persona="  Speak like a concise technical co-founder.  ",
            memories=[
                SimpleNamespace(id="m1", content="Prefers Python 3.12"),
                SimpleNamespace(id="m2", content="Lives in Berlin"),
            ],
        )
        self.assertIn("Persona:\nSpeak like a concise technical co-founder.", instructions)
        self.assertIn("User memory:", instructions)
        self.assertIn("- [m1] Prefers Python 3.12", instructions)
        self.assertIn("- [m2] Lives in Berlin", instructions)
        self.assertLess(instructions.index("Persona:"), instructions.index("User memory:"))
        self.assertLess(instructions.index("User memory:"), instructions.index("Today's date:"))

    def test_blank_persona_and_empty_memories_are_omitted(self):
        instructions = build_chat_instructions(
            today="1 December 2026",
            persona="   \n\t ",
            memories=[SimpleNamespace(id="m1", content="   ")],
        )
        self.assertNotIn("Persona:", instructions)
        self.assertNotIn("User memory:", instructions)


if __name__ == "__main__":
    unittest.main()
