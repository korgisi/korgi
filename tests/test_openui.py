"""Unit tests for the `openui-lang` v1 parser, capability gating, `ui_prompt`
tool, and structured interactive UI answer normalization/formatting."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic_ai import Agent, CallDeferred, ModelRetry

from src.api.services.chats import ChatsService
from src.core.openui import (
    OPENUI_ALL_COMPONENTS,
    OpenUIParseError,
    extract_openui_field_labels,
    parse_client_capabilities,
    parse_openui_program,
    supports_openui,
    validate_openui_program,
)
from src.domain.message.pagination import MessagePage
from src.tools.ui_prompt import ui_prompt
from src.workflow.context import build_chat_instructions
from src.workflow.run_requests import (
    format_question_tool_result,
    normalize_question_answer,
    request_push_preview,
)


class TestOpenUICapabilitiesAndParser(unittest.TestCase):
    def test_parses_capabilities_header_and_checks_openui_support(self) -> None:
        self.assertEqual(parse_client_capabilities(None), ())
        self.assertEqual(parse_client_capabilities("  "), ())
        caps = parse_client_capabilities(" openui-v1 , Mermaid-v1, OPENUI-V1 ")
        self.assertEqual(caps, ("openui-v1", "mermaid-v1"))
        self.assertTrue(supports_openui(caps))
        self.assertFalse(supports_openui(("mermaid-v1",)))
        self.assertFalse(supports_openui(None))

    def test_gates_prompt_instructions_on_client_capability(self) -> None:
        legacy = build_chat_instructions(today="11 December 2026")
        self.assertNotIn("openui-lang", legacy)
        self.assertNotIn("ui_prompt", legacy)

        modern = build_chat_instructions(
            today="11 December 2026",
            client_capabilities=("openui-v1",),
        )
        self.assertIn("openui-lang", modern)
        self.assertIn("ui_prompt", modern)

    def test_parses_all_v1_display_and_layout_components(self) -> None:
        dsl = """
        # Comment line
        // Another comment
        t1 = Text("Quarterly **highlights**", style="lead")
        b1 = Badge("Healthy", tone="success")
        c1 = Callout("Note", "All regions nominal", tone="info")
        kv = KeyValue([{ key: "Region", value: "eu-central" }, { "key": "P99", "value": "19ms" }])
        tbl = Table(["Service", "Uptime"], [["API", "99.98%"], ["Worker", "99.95%"]])
        s1 = Stat("MRR", "$42.8k", delta="+8.1%", trend="up")
        p1 = Progress("Budget", 64, max=100, tone="accent")
        steps = Steps([{ title: "Build", status: "done" }, { title: "Deploy", status: "current" }])
        bar = BarChart("Throughput", [{ label: "Mon", value: 120 }, { label: "Tue", value: 145 }])
        line = LineChart("Latency", [{ label: "09:00", value: 24.5 }, { label: "10:00", value: 19.2 }])
        row = Row([s1, p1])
        card = Card("Metrics", [t1, b1, row, bar, line], subtitle="Live", badge="v1")
        details = Details("Raw breakdown", [c1, kv, tbl, steps], open=false)
        tabs = Tabs([{ label: "Summary", content: card }, { label: "Details", content: details }])
        root = Stack([tabs])
        """
        program = parse_openui_program(dsl)
        self.assertEqual(program.root_name, "root")
        self.assertFalse(program.has_interactive_components)
        expected_non_interactive = OPENUI_ALL_COMPONENTS - {
            "Choice",
            "Input",
            "DateInput",
            "Slider",
            "Button",
        }
        self.assertEqual(program.reachable_components, expected_non_interactive)

    def test_strips_outer_fences_and_extracts_interactive_field_labels(self) -> None:
        fenced = """```openui-lang
        tier = Choice("tier", "Plan Tier", ["Starter", "Pro"], multiple=false)
        seats = Slider("seats", "Team Seats", 1, 100, step=1, default=10)
        when = DateInput("start", "Start Date", mode="date")
        org = Input("org", "Organization", placeholder="Korgi")
        go = Button("Continue", value="continue", tone="primary")
        root = Stack([tier, seats, when, org, go])
        ```"""
        program = validate_openui_program(fenced, require_interactive=True)
        self.assertTrue(program.has_interactive_components)
        self.assertNotIn("```", program.source)
        self.assertEqual(
            extract_openui_field_labels(fenced),
            {
                "tier": "Plan Tier",
                "seats": "Team Seats",
                "start": "Start Date",
                "org": "Organization",
            },
        )

    def test_rejects_unknown_components_undefined_refs_and_cycles(self) -> None:
        with self.assertRaisesRegex(OpenUIParseError, "Unknown component"):
            parse_openui_program('root = SparkleChart("Title")')

        with self.assertRaisesRegex(OpenUIParseError, "Undefined"):
            parse_openui_program("root = Stack([missing_child])")

        with self.assertRaisesRegex(OpenUIParseError, "Cyclic"):
            parse_openui_program("a = Stack([b])\nb = Stack([a])\nroot = Stack([a])")

        with self.assertRaisesRegex(OpenUIParseError, "interactive component"):
            validate_openui_program(
                't = Text("Display only")\nroot = Stack([t])',
                require_interactive=True,
            )

    def test_memoizes_shared_dag_references_and_enforces_expansion_and_signature_bounds(
        self,
    ) -> None:
        # 30-level diamond DAG has >1B leaves if expanded naively, but only 33 bindings.
        # Memoized traversal rejects it immediately on expanded-node budget and extracts
        # field labels in linear O(V + E) time without hanging.
        lines = ['n0 = Badge("Shared")']
        for idx in range(1, 31):
            lines.append(f"n{idx} = Stack([n{idx - 1}, n{idx - 1}])")
        lines.append('x = Input("x", "Label X")')
        lines.append("root = Stack([x, n30])")
        diamond = "\n".join(lines)

        with self.assertRaisesRegex(OpenUIParseError, "maximum node count"):
            parse_openui_program(diamond)
        self.assertEqual(extract_openui_field_labels(diamond), {"x": "Label X"})

        # Interactive controls hidden in unrendered kwargs or non-submitting buttons
        # alone must not pass `require_interactive=True`.
        with self.assertRaisesRegex(OpenUIParseError, "submittable interactive"):
            validate_openui_program(
                't = Text("Hello", extra=Button("OK"))\nroot = Stack([t])',
                require_interactive=True,
            )
        with self.assertRaisesRegex(OpenUIParseError, "submittable interactive"):
            validate_openui_program(
                'b = Button("Cancel", submit=false)\nroot = Stack([b])',
                require_interactive=True,
            )
        with self.assertRaisesRegex(OpenUIParseError, "Choice `options`"):
            validate_openui_program(
                'c = Choice("env", "Environment", [])\nroot = Stack([c])',
                require_interactive=True,
            )

        # Deep acyclic reference chains are rejected cleanly before interpreter recursion exhaustion.
        chain = ['b0 = Text("leaf")']
        for idx in range(1, 60):
            chain.append(f"b{idx} = Stack([b{idx - 1}])")
        chain.append("root = Stack([b59])")
        with self.assertRaisesRegex(OpenUIParseError, "maximum depth"):
            parse_openui_program("\n".join(chain))


class TestUiPromptToolAndAnswerLifecycle(unittest.TestCase):
    def test_ui_prompt_schema_marks_both_prompt_and_ui_required(self) -> None:
        agent = Agent("test", tools=[ui_prompt])
        tool_def = agent._function_toolset.tools["ui_prompt"].tool_def
        self.assertEqual(
            set(tool_def.parameters_json_schema.get("required") or ()),
            {"prompt", "ui"},
        )

    def test_ui_prompt_raises_call_deferred_with_clean_payload(self) -> None:
        dsl = """
        choice = Choice("mode", "Execution mode", ["Fast", "Thorough"])
        btn = Button("Run", value="run")
        root = Stack([choice, btn])
        """
        with self.assertRaises(CallDeferred) as ctx:
            ui_prompt(prompt="  Choose execution mode  ", ui=dsl)

        self.assertEqual(ctx.exception.metadata["kind"], "question")
        payload = ctx.exception.metadata["payload"]
        self.assertEqual(payload["prompt"], "Choose execution mode")
        self.assertIn('Choice("mode"', payload["ui"])

    def test_ui_prompt_raises_model_retry_on_invalid_or_passive_dsl(self) -> None:
        with self.assertRaises(ModelRetry):
            ui_prompt(prompt="Pick one", ui='t = Text("No inputs")\nroot = Stack([t])')

        with self.assertRaises(ModelRetry):
            ui_prompt(prompt="   ", ui='b = Button("OK")\nroot = Stack([b])')

    def test_normalizes_and_formats_structured_ui_answers(self) -> None:
        payload = {
            "prompt": "Configure backup",
            "ui": (
                'freq = Choice("freq", "Backup frequency", ["Hourly", "Daily"])\n'
                'days = Slider("retention", "Retention days", 1, 90, default=14)\n'
                'tags = Choice("tags", "Targets", ["DB", "Files"], multiple=true)\n'
                'btn = Button("Apply", value="apply")\n'
                "root = Stack([freq, days, tags, btn])"
            ),
        }
        normalized = normalize_question_answer(
            payload,
            {
                "button": "  Apply ",
                "value": "apply",
                "values": {
                    "freq": "Daily",
                    "retention": 30,
                    "tags": ["DB", "Files"],
                },
                "note": "  Run at 02:00 UTC ",
            },
        )
        self.assertEqual(
            normalized,
            {
                "via": "ui",
                "button": "Apply",
                "value": "apply",
                "values": {
                    "freq": "Daily",
                    "retention": 30,
                    "tags": ["DB", "Files"],
                },
                "note": "Run at 02:00 UTC",
            },
        )
        rendered = format_question_tool_result(payload, normalized)
        self.assertIn("Configure backup", rendered)
        self.assertIn("- Action: Apply (apply)", rendered)
        self.assertIn("- Backup frequency (freq): Daily", rendered)
        self.assertIn("- Retention days (retention): 30", rendered)
        self.assertIn("- Targets (tags): DB, Files", rendered)
        self.assertIn("Note: Run at 02:00 UTC", rendered)

        req = SimpleNamespace(kind="question", payload=payload, tool_name="ui_prompt")
        self.assertEqual(request_push_preview(req), "Configure backup")

    def test_rejects_empty_or_malformed_ui_answers(self) -> None:
        payload = {"prompt": "Confirm", "ui": 'b = Button("OK")\nroot = Stack([b])'}
        for bad in (
            {"values": {}},
            {"button": "   "},
            {"values": "not-a-dict"},
            {"values": {"nested": {"bad": 1}}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_question_answer(payload, bad)


class TestChatDetailAnsweredRequestsSerialization(unittest.IsolatedAsyncioTestCase):
    async def test_chats_service_get_surfaces_answered_requests_with_answer_payload(
        self,
    ) -> None:
        now = datetime(2026, 12, 12, 6, 0, tzinfo=UTC)
        fake_chat = SimpleNamespace(
            id="c-ui",
            bot_id=None,
            title="Release Config",
            model_id="anthropic/claude-sonnet-4",
            is_incognito=False,
            pinned_at=None,
            created_at=now,
            updated_at=now,
        )
        fake_answered = SimpleNamespace(
            id="req-ui-1",
            run_id="run-ui-1",
            kind="question",
            status="answered",
            tool_call_id="tc-ui-1",
            tool_name="ui_prompt",
            payload={
                "prompt": "Choose env",
                "ui": 'b = Button("Deploy")\nroot = Stack([b])',
            },
            answer={
                "via": "ui",
                "button": "Deploy",
                "value": "deploy_now",
                "values": {"env": "Production"},
                "note": "Ship it",
            },
            created_at=now,
            answered_at=now,
        )
        service = ChatsService(engine=SimpleNamespace())  # type: ignore[arg-type]
        with (
            patch(
                "src.api.services.chats.ChatRepository.get_owned",
                AsyncMock(return_value=fake_chat),
            ),
            patch(
                "src.api.services.chats.MessageRepository.list_chat_and_queued_rows_page",
                AsyncMock(
                    return_value=(
                        MessagePage(rows=[], has_more=False, next_cursor=None),
                        [],
                    )
                ),
            ),
            patch(
                "src.api.services.chats.BookmarkRepository.created_at_by_message",
                AsyncMock(return_value={}),
            ),
            patch(
                "src.api.services.chats.RunRequestRepository.list_chat_requests_snapshot",
                AsyncMock(return_value=([], [fake_answered])),
            ),
            patch(
                "src.api.services.chats.TodoRepository.list_for_user_chat",
                AsyncMock(return_value=[]),
            ),
            patch(
                "src.api.services.chats.GoalRepository.get_active_for_chat",
                AsyncMock(return_value=None),
            ),
            patch(
                "src.api.services.chats.ArtifactRepository.list_for_chat",
                AsyncMock(return_value=[]),
            ),
            patch(
                "src.api.services.chats.ScheduledJobRepository.list_pending_for_chat",
                AsyncMock(return_value=[]),
            ),
        ):
            detail = await service.get("c-ui", "u1")

        dumped = detail.model_dump(by_alias=True)
        self.assertEqual(dumped["pendingRequests"], [])
        self.assertEqual(len(dumped["answeredRequests"]), 1)
        item = dumped["answeredRequests"][0]
        self.assertEqual(item["id"], "req-ui-1")
        self.assertEqual(item["toolName"], "ui_prompt")
        self.assertEqual(item["answer"]["button"], "Deploy")
        self.assertEqual(item["answer"]["values"], {"env": "Production"})
        self.assertIsNotNone(item["answeredAt"])

    def test_rejects_duplicate_normalized_field_ids_and_form_only_answers_for_ordinary_questions(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            OpenUIParseError, "Duplicate interactive field id 'env'"
        ):
            validate_openui_program(
                'a = Choice("env", "First Env", ["A", "B"])\n'
                'b = Input(" env ", "Second Env")\n'
                "root = Stack([a, b])",
                require_interactive=True,
            )

        with self.assertRaisesRegex(
            OpenUIParseError, "Duplicate interactive field id 'x'"
        ):
            validate_openui_program(
                'x = Input("x", "Name")\nroot = Stack([x, x])',
                require_interactive=True,
            )

        ordinary_payload = {"questions": [{"question": "Confirm?"}]}
        with self.assertRaisesRegex(ValueError, "must include 'answers', 'text'"):
            normalize_question_answer(ordinary_payload, {"button": "Deploy"})
        with self.assertRaisesRegex(ValueError, "must include 'answers', 'text'"):
            normalize_question_answer(
                ordinary_payload,
                {"values": {"env": "Production"}},
            )
        ui_payload = {
            "prompt": "Pick env",
            "ui": 'env = Choice("env", "Environment", ["Staging", "Prod"])\nroot = Stack([env])',
        }
        self.assertEqual(
            normalize_question_answer(ui_payload, {"values": {"env": "Prod"}}),
            {"via": "ui", "values": {"env": "Prod"}},
        )

    async def test_mixed_wait_partial_text_reply_and_form_resume_preserves_provider_tool_return_order(
        self,
    ) -> None:
        import asyncio
        from typing import Any

        from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults
        from pydantic_ai.messages import (
            ModelRequest,
            ToolCallPart,
            ToolReturnPart,
            UserPromptPart,
        )
        from pydantic_ai.models import ModelRequestParameters
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider

        from evals.harness.scripted import ScriptedModel, ScriptedTurn
        from src.tools.question import question
        from src.tools.ui_prompt import ui_prompt
        from src.workflow.history import prepare_chat_history
        from src.workflow.loop import run_step_loop
        from src.workflow.state import WorkflowDeps

        observed_provider_requests: list[list[Any]] = []
        ui_dsl = (
            'env = Choice("env", "Environment", ["Staging", "Production"])\n'
            'submit = Button("Deploy", value="deploy_now")\n'
            "root = Stack([env, submit])"
        )

        # Pass 1: model emits both `question` and `ui_prompt`, pausing in `waiting_input`.
        pass1_model = ScriptedModel(
            [
                ScriptedTurn(
                    tool_calls=[
                        ToolCallPart(
                            tool_name="question",
                            args={
                                "questions": [
                                    {
                                        "question": "Keep logs for 30 days?",
                                        "header": "Logs",
                                        "options": [{"label": "Yes"}, {"label": "No"}],
                                    }
                                ]
                            },
                            tool_call_id="tc-q-1",
                        ),
                        ToolCallPart(
                            tool_name="ui_prompt",
                            args={"prompt": "Select environment", "ui": ui_dsl},
                            tool_call_id="tc-ui-1",
                        ),
                    ]
                )
            ]
        )
        agent1: Agent[Any, str | DeferredToolRequests] = Agent(
            pass1_model,
            output_type=[str, DeferredToolRequests],
            tools=[question, ui_prompt],
        )
        persisted_rows: list[Any] = []

        async def _persist(msgs: list[Any]) -> None:
            persisted_rows[:] = list(msgs)

        deps1 = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c-order",
            resource_id="u1",
            run_id="r-order",
            prompt="Deploy my app",
            context_instructions="",
            final_text_collector=[],
            persist_steps=_persist,
            client_capabilities=("openui-v1",),
        )
        res1 = await run_step_loop(
            deps1,
            agent_factory=lambda: agent1,
            prompt="Deploy my app",
            usage_agent_name="chat",
            usage_model_name="",
        )
        self.assertEqual(res1.status, "waiting_input")
        self.assertEqual(len(res1.pending_requests), 2)

        # Partial chat reply answers ONLY `question` (`tc-q-1`), storing its tool
        # return AND the user's message row before `tc-ui-1` is answered.
        persisted_rows.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="question",
                        content="The user replied instead: Yes, keep logs",
                        tool_call_id="tc-q-1",
                    )
                ]
            )
        )
        persisted_rows.append(
            ModelRequest(parts=[UserPromptPart(content="Yes, keep logs")])
        )

        # Pass 2: user submits the `ui_prompt` form; verify the actual message list
        # handed to the model AND its OpenAI/OpenRouter wire mapping.
        pass2_model = ScriptedModel(
            [ScriptedTurn(text="Deploying to Production with 30-day logs.")],
            on_request=lambda msgs: observed_provider_requests.append(list(msgs)),
        )
        agent2: Agent[Any, str | DeferredToolRequests] = Agent(
            pass2_model,
            output_type=[str, DeferredToolRequests],
            tools=[question, ui_prompt],
        )
        ui_req = next(r for r in res1.pending_requests if r.tool_name == "ui_prompt")
        ui_norm = normalize_question_answer(
            ui_req.payload,
            {"button": "Deploy", "values": {"env": "Production"}},
        )
        ui_tool_text = format_question_tool_result(ui_req.payload, ui_norm)

        async def _persist_resumed(msgs: list[Any]) -> None:
            persisted_rows[:] = list(msgs)

        deps2 = WorkflowDeps(
            event_queue=asyncio.Queue(),
            abort_event=asyncio.Event(),
            thread_id="c-order",
            resource_id="u1",
            run_id="r-order",
            prompt="Deploy my app",
            context_instructions="",
            final_text_collector=[],
            message_history=list(persisted_rows),
            existing_steps=list(persisted_rows[1:]),
            resuming=True,
            deferred_tool_results=DeferredToolResults(calls={"tc-ui-1": ui_tool_text}),
            persist_steps=_persist_resumed,
            client_capabilities=("openui-v1",),
        )
        res2 = await run_step_loop(
            deps2,
            agent_factory=lambda: agent2,
            prompt="Deploy my app",
            usage_agent_name="chat",
            usage_model_name="",
        )
        self.assertEqual(res2.status, "completed")
        self.assertEqual(len(observed_provider_requests), 1)

        openai_model = OpenAIChatModel(
            "gpt-4o", provider=OpenAIProvider(api_key="test-key")
        )
        live_wire = await openai_model._map_messages(
            observed_provider_requests[0], ModelRequestParameters()
        )
        self.assertEqual(
            [m.get("role") for m in live_wire],
            ["user", "assistant", "tool", "tool", "user"],
        )
        self.assertEqual(
            [m.get("tool_call_id") for m in live_wire if m.get("role") == "tool"],
            ["tc-q-1", "tc-ui-1"],
        )
        self.assertEqual(live_wire[-1].get("content"), "Yes, keep logs")

        # Subsequent turn reload via `prepare_chat_history` also keeps all tool
        # returns ahead of the user message with no synthetic orphan or duplicate.
        reloaded = prepare_chat_history(persisted_rows)
        reloaded_wire = await openai_model._map_messages(
            reloaded, ModelRequestParameters()
        )
        self.assertEqual(
            [m.get("role") for m in reloaded_wire],
            ["user", "assistant", "tool", "tool", "user", "assistant"],
        )


if __name__ == "__main__":
    unittest.main()
