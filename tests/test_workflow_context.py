import unittest
from types import SimpleNamespace

from src.domain.chat_run.models import TRIGGER_SCHEDULED, TRIGGER_USER
from src.workflow.context import build_chat_instructions, build_scheduled_trigger_prompt


class TestBuildChatInstructions(unittest.TestCase):
    def test_instructions_include_date_and_response_task(self):
        instructions = build_chat_instructions(today="23 November 2026")
        self.assertIn("Today's date:\n23 November 2026", instructions)
        self.assertIn("Response task:", instructions)
        self.assertNotIn("Persona:", instructions)
        self.assertNotIn("User memory:", instructions)
        self.assertNotIn("Scheduled run:", instructions)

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

    def test_scheduled_trigger_adds_scheduled_run_instructions(self):
        instructions = build_chat_instructions(
            today="1 December 2026",
            trigger=TRIGGER_SCHEDULED,
        )
        self.assertIn("Scheduled run:", instructions)
        self.assertIn("Do NOT reply with a bare acknowledgement", instructions)
        self.assertIn("do NOT re-schedule this task", instructions)
        self.assertIn("Execute the triggered scheduled instruction now", instructions)
        self.assertNotIn("Answer the latest user message", instructions)

        user_instructions = build_chat_instructions(
            today="1 December 2026",
            trigger=TRIGGER_USER,
        )
        self.assertNotIn("Scheduled run:", user_instructions)
        self.assertIn("Answer the latest user message", user_instructions)

    def test_build_scheduled_trigger_prompt_formats_routine_and_follow_up(self):
        routine_prompt = build_scheduled_trigger_prompt(
            "routine",
            title="  Morning briefing  ",
            instruction="  Check updates and summarize.  ",
        )
        self.assertTrue(
            routine_prompt.startswith("[Scheduled routine triggered: Morning briefing]\n")
        )
        self.assertIn("Execute this routine now", routine_prompt)
        self.assertTrue(routine_prompt.endswith("\n\nCheck updates and summarize."))

        follow_up_prompt = build_scheduled_trigger_prompt(
            "follow_up",
            title="",
            instruction="Send reminder.",
        )
        self.assertTrue(
            follow_up_prompt.startswith("[Scheduled follow-up triggered]\n")
        )
        self.assertIn("Execute this scheduled follow-up now", follow_up_prompt)
        self.assertTrue(follow_up_prompt.endswith("\n\nSend reminder."))


if __name__ == "__main__":
    unittest.main()
