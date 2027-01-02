import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pydantic_ai import DeferredToolRequests
from pydantic_ai.messages import BinaryImage
from pydantic_ai.tools import ToolDefinition
from pydantic_ai_skills import SkillsCapability

from src.deps import RunDeps
from src.workflow import agents, prompts
from src.workflow.tool_errors import ToolErrorRepair


class _MockAgent(dict):
    """Mimics an Agent instance so the factory can call .instructions()."""

    def instructions(self, *args, **kwargs) -> None:
        pass


class TestWorkflowAgents(unittest.TestCase):
    def tearDown(self) -> None:
        agents.chat_agent.cache_clear()

    def test_chat_agent_has_skills_capability(self) -> None:
        with patch(
            "src.workflow.agents.Agent",
            side_effect=lambda *args, **kwargs: _MockAgent(**kwargs),
        ):
            chat_kwargs = agents.chat_agent()

        self.assertEqual(chat_kwargs["output_retries"], 3)

        chat_capabilities = chat_kwargs["capabilities"]
        self.assertTrue(
            any(
                isinstance(capability, SkillsCapability)
                for capability in chat_capabilities
            )
        )

    def test_chat_agent_returns_tool_errors_to_the_model(self) -> None:
        with patch(
            "src.workflow.agents.Agent",
            side_effect=lambda *args, **kwargs: _MockAgent(**kwargs),
        ):
            chat_kwargs = agents.chat_agent()

        self.assertTrue(
            any(
                isinstance(capability, ToolErrorRepair)
                for capability in chat_kwargs["capabilities"]
            )
        )
        # pydantic-ai's per-tool retry limit should allow several self-corrections.
        self.assertGreaterEqual(chat_kwargs["retries"], 3)

    def test_chat_agent_tools(self) -> None:
        with patch(
            "src.workflow.agents.Agent",
            side_effect=lambda *args, **kwargs: _MockAgent(**kwargs),
        ):
            chat_kwargs = agents.chat_agent()

        tool_names = {tool.__name__ for tool in chat_kwargs["tools"]}
        self.assertEqual(
            tool_names,
            {
                "calculate",
                "get_current_datetime",
                "generic_http_fetch",
                "memory",
                "question",
                "routine",
                "schedule_follow_up",
                "search_chats",
                "get_chat_message",
                "read_tool_output",
                "retrieve_attachment",
                "task",
                "todo_write",
                "todo_read",
                "artifact_create",
                "artifact_update",
                "artifact_read",
                "create_file",
                "list_bots",
                "ask_bot",
                "hand_off_to_bot",
                "goal_complete",
                "ui_prompt",
                "mcp_search_tools",
                "mcp_call_tool",
            },
        )
        self.assertEqual(
            chat_kwargs["output_type"], [str, BinaryImage, DeferredToolRequests]
        )
        self.assertIs(chat_kwargs["prepare_tools"], agents.hide_incognito_tools)
        self.assertNotIn("history_processors", chat_kwargs)
        self.assertIn("instructions", chat_kwargs)
        self.assertNotIn("system_prompt", chat_kwargs)

    def test_compaction_agent_uses_small_model(self) -> None:
        agents.compaction_agent.cache_clear()
        self.addCleanup(agents.compaction_agent.cache_clear)
        with patch(
            "src.workflow.agents.Agent",
            side_effect=lambda *args, **kwargs: _MockAgent(model=args[0], **kwargs),
        ):
            compaction_kwargs = agents.compaction_agent()

        self.assertEqual(compaction_kwargs["name"], "compaction")
        self.assertEqual(compaction_kwargs["system_prompt"], prompts.COMPACTION)
        self.assertEqual(
            compaction_kwargs["model_settings"]["extra_headers"]["HTTP-Referer"],
            "https://korgi.si",
        )
        self.assertEqual(
            compaction_kwargs["model_settings"]["extra_headers"]["X-OpenRouter-Title"],
            "Korgi",
        )
        # `openrouter_reasoning` is resolved dynamically per `.run()` call so
        # non-reasoning `SMALL_MODEL`s are not sent unsupported parameters and
        # `OpenRouterModel.prepare_request` cannot mutate cached `model_settings`.
        self.assertNotIn("openrouter_reasoning", compaction_kwargs["model_settings"])

    def test_helper_agents_do_not_bake_mutable_reasoning_into_singleton_settings(
        self,
    ) -> None:
        for factory in (
            agents.compaction_agent,
            agents.chat_title_agent,
            agents.error_explanation_agent,
            agents.goal_verifier_agent,
        ):
            factory.cache_clear()
            self.addCleanup(factory.cache_clear)

        with patch(
            "src.workflow.agents.Agent",
            side_effect=lambda *args, **kwargs: _MockAgent(model=args[0], **kwargs),
        ):
            for factory in (
                agents.chat_title_agent,
                agents.error_explanation_agent,
                agents.goal_verifier_agent,
            ):
                self.assertNotIn(
                    "openrouter_reasoning",
                    factory()["model_settings"],
                )

    def test_removed_features_are_gone_from_the_prompt(self) -> None:
        for removed in ("blueprint", "docx", "send_email", "web_search", "web_extract"):
            self.assertNotIn(removed, prompts.CHAT.lower())

    def test_incognito_hides_history_and_write_tools(self) -> None:
        self.assertEqual(
            agents.INCOGNITO_DISABLED_TOOLS,
            frozenset(
                {
                    "schedule_follow_up",
                    "routine",
                    "memory",
                    "search_chats",
                    "get_chat_message",
                    "todo_write",
                    "todo_read",
                    "goal_complete",
                }
            ),
        )

    def test_hide_incognito_tools_excludes_write_and_todo_tools(self) -> None:
        tool_defs = [
            ToolDefinition(name=name, description="")
            for name in (
                "calculate",
                "schedule_follow_up",
                "memory",
                "search_chats",
                "todo_write",
                "todo_read",
                "question",
                "goal_complete",
                "ui_prompt",
            )
        ]
        incognito_ctx = SimpleNamespace(deps=RunDeps(thread_id="c1", incognito=True))
        normal_ctx = SimpleNamespace(deps=RunDeps(thread_id="c1", incognito=False))
        openui_ctx = SimpleNamespace(
            deps=RunDeps(
                thread_id="c1",
                incognito=False,
                client_capabilities=("openui-v1",),
            )
        )
        goal_ctx = SimpleNamespace(
            deps=RunDeps(thread_id="c1", incognito=False, goal_id="g1")
        )

        visible_incognito = asyncio.run(
            agents.hide_incognito_tools(incognito_ctx, tool_defs)  # type: ignore[arg-type]
        )
        visible_normal = asyncio.run(
            agents.hide_incognito_tools(normal_ctx, tool_defs)  # type: ignore[arg-type]
        )
        visible_openui = asyncio.run(
            agents.hide_incognito_tools(openui_ctx, tool_defs)  # type: ignore[arg-type]
        )
        visible_goal = asyncio.run(
            agents.hide_incognito_tools(goal_ctx, tool_defs)  # type: ignore[arg-type]
        )

        self.assertEqual(
            [tool.name for tool in visible_incognito],
            ["calculate", "question"],
        )
        self.assertEqual(
            [tool.name for tool in visible_normal],
            [
                "calculate",
                "schedule_follow_up",
                "memory",
                "search_chats",
                "todo_write",
                "todo_read",
                "question",
            ],
        )
        self.assertIn("ui_prompt", [tool.name for tool in visible_openui])
        self.assertIn("goal_complete", [tool.name for tool in visible_goal])

    def test_chat_agent_uses_openrouter_cache_and_provider_sort_settings(self) -> None:
        with patch(
            "src.workflow.agents.Agent",
            side_effect=lambda *args, **kwargs: _MockAgent(**kwargs),
        ):
            chat_kwargs = agents.chat_agent()

        model_settings = chat_kwargs["model_settings"]
        self.assertTrue(model_settings["parallel_tool_calls"])
        self.assertEqual(
            model_settings["openrouter_provider"],
            {"sort": "latency", "allow_fallbacks": True},
        )
        self.assertTrue(model_settings["openrouter_cache_instructions"])
        self.assertTrue(model_settings["openrouter_cache_tool_definitions"])
        self.assertTrue(model_settings["openrouter_cache_messages"])

    def test_datetime_instruction_is_date_only_and_byte_stable_across_seconds(
        self,
    ) -> None:
        from datetime import UTC, datetime

        ctx = SimpleNamespace(
            deps=RunDeps(thread_id="c1", timezone="Europe/Ljubljana")
        )
        t1 = datetime(2026, 12, 29, 10, 0, 1, tzinfo=UTC)
        t2 = datetime(2026, 12, 29, 10, 15, 59, tzinfo=UTC)
        with patch("src.workflow.agents.datetime") as mocked_dt:
            mocked_dt.now.return_value = t1
            first = asyncio.run(
                agents._current_datetime_with_timezone_prompt(ctx)  # type: ignore[arg-type]
            )
            mocked_dt.now.return_value = t2
            second = asyncio.run(
                agents._current_datetime_with_timezone_prompt(ctx)  # type: ignore[arg-type]
            )

        self.assertEqual(first, second)
        self.assertEqual(
            first,
            "Today's date (UTC): 2026-12-29, User timezone: Europe/Ljubljana",
        )
