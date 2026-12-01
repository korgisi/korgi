from __future__ import annotations

import asyncio
import unittest

import json
from unittest.mock import patch

from pydantic_ai.exceptions import ModelHTTPError

from src.workflow.error_utils import (
    PROVIDER_ACCOUNT_MESSAGE,
    CATEGORY_INTERNAL,
    CATEGORY_MODEL,
    CATEGORY_NETWORK,
    CATEGORY_TIMEOUT,
    categorise_error,
    is_provider_account_error,
    stream_error_explanation,
)


class TestCategoriseError(unittest.TestCase):
    def test_asyncio_timeout_maps_to_timeout(self) -> None:
        self.assertEqual(categorise_error(asyncio.TimeoutError()), CATEGORY_TIMEOUT)

    def test_name_containing_timeout_maps_to_timeout(self) -> None:
        class MyTimeoutError(Exception):
            pass

        self.assertEqual(categorise_error(MyTimeoutError()), CATEGORY_TIMEOUT)

    def test_connection_error_maps_to_network(self) -> None:
        self.assertEqual(categorise_error(ConnectionError("refused")), CATEGORY_NETWORK)

    def test_unknown_exception_maps_to_internal(self) -> None:
        self.assertEqual(categorise_error(ValueError("oops")), CATEGORY_INTERNAL)
        self.assertEqual(categorise_error(RuntimeError("boom")), CATEGORY_INTERNAL)
        self.assertEqual(categorise_error(KeyError("key")), CATEGORY_INTERNAL)

    def test_raw_message_is_not_used_for_categorisation(self) -> None:
        # Even if the message contains a sensitive-looking string, the
        # category is determined solely by the exception type — never by
        # parsing the message text.
        err = RuntimeError("token=sk-abc123 url=https://internal.example.com/secret")
        self.assertEqual(categorise_error(err), CATEGORY_INTERNAL)

    def test_model_error_by_name(self) -> None:
        class UnexpectedModelBehavior(Exception):
            pass

        self.assertEqual(
            categorise_error(UnexpectedModelBehavior("bad output")), CATEGORY_MODEL
        )


class TestProviderAccountError(unittest.IsolatedAsyncioTestCase):
    def test_refused_key_and_empty_credit_are_account_errors(self) -> None:
        for status in (401, 402, 403):
            self.assertTrue(
                is_provider_account_error(ModelHTTPError(status, "openrouter:m"))
            )

    def test_other_failures_are_not(self) -> None:
        self.assertFalse(is_provider_account_error(ModelHTTPError(500, "openrouter:m")))
        self.assertFalse(is_provider_account_error(ModelHTTPError(429, "openrouter:m")))
        self.assertFalse(is_provider_account_error(RuntimeError("boom")))

    async def test_streams_a_static_message_without_calling_the_model(self) -> None:
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        with patch("src.workflow.error_utils.error_explanation_agent") as agent:
            await stream_error_explanation(
                queue=queue, prompt="hi", error=ModelHTTPError(401, "openrouter:m")
            )
        agent.assert_not_called()
        events = []
        while not queue.empty():
            events.append(json.loads(queue.get_nowait()))
        self.assertEqual(
            [event["type"] for event in events], ["text-start", "text-delta", "text-end"]
        )
        self.assertEqual(events[1]["delta"], PROVIDER_ACCOUNT_MESSAGE)


if __name__ == "__main__":
    unittest.main()
