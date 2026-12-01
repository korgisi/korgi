import unittest
from types import SimpleNamespace

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from src.workflow.history import (
    dump_model_message,
    load_model_message,
    repair_orphaned_tool_calls,
    rows_to_model_messages,
    starts_ui_message,
    with_ui_files,
)


def _rows(messages: list, *, run_id: str = "r1", first_role: str = "user") -> list:
    """`message` rows as one run writes them: user request, then the turn."""
    return [
        SimpleNamespace(
            id=f"{run_id}-{seq}",
            role=first_role if seq == 0 else "assistant",
            run_id=run_id,
            seq=seq,
            content=dump_model_message(message),
        )
        for seq, message in enumerate(messages)
    ]


def _turn(prompt: str, tool_output: str) -> list:
    return [
        ModelRequest(parts=[UserPromptPart(content=prompt)]),
        ModelResponse(parts=[ToolCallPart(tool_name="web_search", tool_call_id="c-" + prompt)]),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name="web_search", tool_call_id="c-" + prompt, content=tool_output
                )
            ]
        ),
        ModelResponse(parts=[TextPart(content="answer " + prompt)]),
    ]


class TestRowsToModelMessages(unittest.TestCase):
    def test_round_trips_one_model_message_per_row(self):
        stored = _turn("one", "result")
        trigger = SimpleNamespace(
            id="t",
            role="data",
            run_id=None,
            seq=0,
            content={"kind": "request", "parts": [], "metadata": {"dataParts": []}},
        )
        empty = SimpleNamespace(
            id="e",
            role="assistant",
            run_id=None,
            seq=0,
            content={"kind": "response", "parts": []},
        )

        history = rows_to_model_messages(_rows(stored) + [trigger, empty])

        self.assertEqual(len(history), 4)
        self.assertEqual(history[2].parts[0].content, "result")
        self.assertIsInstance(history[3], ModelResponse)

    def test_ui_files_ride_in_metadata(self):
        message = with_ui_files(
            ModelResponse(parts=[TextPart(content="x")]), [{"type": "file", "url": "k"}]
        )
        content = dump_model_message(message)
        self.assertEqual(content["metadata"], {"files": [{"type": "file", "url": "k"}]})
        self.assertEqual(load_model_message(content).metadata["files"][0]["url"], "k")
        plain = ModelResponse(parts=[TextPart(content="x")])
        self.assertIs(with_ui_files(plain, []), plain)


class TestStartsUiMessage(unittest.TestCase):
    def test_groups_an_agent_turn_and_splits_on_role_run_or_seq_restart(self):
        rows = _rows(_turn("a", "r"), run_id="r1") + _rows(_turn("b", "r"), run_id="r2")
        starts = [
            index
            for index, row in enumerate(rows)
            if starts_ui_message(row, rows[index - 1] if index else None)
        ]
        # 4 UI messages: user r1 (0), assistant r1 (1..3), user r2 (4), assistant r2 (5..7).
        self.assertEqual(starts, [0, 1, 4, 5])

    def test_seq_restart_splits_runs_without_run_id(self):
        forked = _rows(_turn("a", "r"), run_id=None) + _rows(
            [ModelResponse(parts=[TextPart(content="x")])],
            run_id=None,
            first_role="assistant",
        )
        self.assertTrue(starts_ui_message(forked[4], forked[3]))


class TestRepairOrphanedToolCalls(unittest.TestCase):
    def test_leaves_complete_history_untouched(self):
        stored = _turn("one", "result")
        repaired = repair_orphaned_tool_calls(stored)
        self.assertEqual(repaired, stored)

    def test_closes_dangling_tool_call_at_end_of_history(self):
        history = [
            ModelRequest(parts=[UserPromptPart(content="check")]),
            ModelResponse(
                parts=[ToolCallPart(tool_name="web_search", args={"q": "x"}, tool_call_id="c1")]
            ),
        ]
        repaired = repair_orphaned_tool_calls(history)
        self.assertEqual(len(repaired), 3)
        self.assertIsInstance(repaired[2], ModelRequest)
        (part,) = repaired[2].parts
        self.assertIsInstance(part, ToolReturnPart)
        self.assertEqual(part.tool_call_id, "c1")
        self.assertEqual(part.tool_name, "web_search")
        self.assertTrue(part.content["interrupted"])

    def test_closes_dangling_tool_call_before_later_user_turn(self):
        history = [
            ModelRequest(parts=[UserPromptPart(content="first")]),
            ModelResponse(parts=[ToolCallPart(tool_name="calc", tool_call_id="c1")]),
            ModelRequest(parts=[UserPromptPart(content="second")]),
            ModelResponse(parts=[TextPart(content="done")]),
        ]
        repaired = repair_orphaned_tool_calls(history)
        self.assertEqual(len(repaired), 5)
        self.assertIsInstance(repaired[2], ModelRequest)
        self.assertIsInstance(repaired[2].parts[0], ToolReturnPart)
        self.assertEqual(repaired[2].parts[0].tool_call_id, "c1")
        self.assertIsInstance(repaired[3].parts[0], UserPromptPart)

    def test_closes_only_missing_parallel_tool_calls(self):
        history = [
            ModelRequest(parts=[UserPromptPart(content="both")]),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name="calc", tool_call_id="c1"),
                    ToolCallPart(tool_name="clock", tool_call_id="c2"),
                ]
            ),
            ModelRequest(
                parts=[
                    RetryPromptPart(tool_name="calc", tool_call_id="c1", content="bad args"),
                ]
            ),
        ]
        repaired = repair_orphaned_tool_calls(history)
        self.assertEqual(len(repaired), 4)
        (missing,) = repaired[3].parts
        self.assertIsInstance(missing, ToolReturnPart)
        self.assertEqual(missing.tool_call_id, "c2")

    def test_inserts_missing_tool_return_before_mixed_user_request(self):
        history = [
            ModelRequest(parts=[UserPromptPart(content="both")]),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name="calc", tool_call_id="c1"),
                    ToolCallPart(tool_name="clock", tool_call_id="c2"),
                ]
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name="calc", tool_call_id="c1", content="4"),
                    UserPromptPart(content="follow up"),
                ]
            ),
        ]
        repaired = repair_orphaned_tool_calls(history)
        self.assertEqual(len(repaired), 4)
        (missing,) = repaired[2].parts
        self.assertIsInstance(missing, ToolReturnPart)
        self.assertEqual(missing.tool_call_id, "c2")
        self.assertIsInstance(repaired[3].parts[-1], UserPromptPart)


class TestHistoryWithRealAgent(unittest.IsolatedAsyncioTestCase):
    async def test_agent_accepts_stored_history(self):
        from pydantic_ai import Agent
        from pydantic_ai.models.test import TestModel

        stored = _turn("old", "tool output")
        history = rows_to_model_messages(_rows(stored))

        agent = Agent(TestModel(call_tools=[]), instructions="be brief")
        result = await agent.run("new question", message_history=history)

        new = result.new_messages()
        self.assertIsInstance(new[0].parts[0], UserPromptPart)
        self.assertEqual(new[0].parts[0].content, "new question")

    async def test_agent_accepts_new_message_after_dangling_tool_call(self):
        from pydantic_ai import Agent
        from pydantic_ai.models import ModelRequestParameters
        from pydantic_ai.models.function import AgentInfo, FunctionModel
        from pydantic_ai.models.openrouter import OpenRouterModel
        from pydantic_ai.providers.openrouter import OpenRouterProvider

        interrupted = [
            ModelRequest(parts=[UserPromptPart(content="compute 2+2")]),
            ModelResponse(
                parts=[ToolCallPart(tool_name="calc", args={"expr": "2+2"}, tool_call_id="tc1")]
            ),
        ]
        history = repair_orphaned_tool_calls(rows_to_model_messages(_rows(interrupted)))

        seen: list[list] = []

        def respond(messages, _info: AgentInfo) -> ModelResponse:
            seen.append(list(messages))
            return ModelResponse(parts=[TextPart(content="4")])

        agent = Agent(FunctionModel(respond))
        result = await agent.run("try again", message_history=history)

        self.assertEqual(result.output, "4")
        model = OpenRouterModel("openai/gpt-4o", provider=OpenRouterProvider(api_key="test"))
        mapped = await model._map_messages(seen[0], ModelRequestParameters())
        self.assertEqual(
            [item["role"] for item in mapped],
            ["user", "assistant", "tool", "user"],
        )
        self.assertEqual(mapped[2]["tool_call_id"], "tc1")

    async def test_agent_accepts_new_message_after_trailing_tool_return(self):
        from pydantic_ai import Agent
        from pydantic_ai.models import ModelRequestParameters
        from pydantic_ai.models.function import AgentInfo, FunctionModel
        from pydantic_ai.models.openrouter import OpenRouterModel
        from pydantic_ai.providers.openrouter import OpenRouterProvider

        interrupted = [
            ModelRequest(parts=[UserPromptPart(content="compute 2+2")]),
            ModelResponse(
                parts=[ToolCallPart(tool_name="calc", args={"expr": "2+2"}, tool_call_id="tc1")]
            ),
            ModelRequest(
                parts=[ToolReturnPart(tool_name="calc", content="4", tool_call_id="tc1")]
            ),
        ]
        history = repair_orphaned_tool_calls(rows_to_model_messages(_rows(interrupted)))

        seen: list[list] = []

        def respond(messages, _info: AgentInfo) -> ModelResponse:
            seen.append(list(messages))
            return ModelResponse(parts=[TextPart(content="4")])

        agent = Agent(FunctionModel(respond))
        result = await agent.run("try again", message_history=history)

        self.assertEqual(result.output, "4")
        model = OpenRouterModel("openai/gpt-4o", provider=OpenRouterProvider(api_key="test"))
        mapped = await model._map_messages(seen[0], ModelRequestParameters())
        self.assertEqual(
            [item["role"] for item in mapped],
            ["user", "assistant", "tool", "user"],
        )


if __name__ == "__main__":
    unittest.main()
