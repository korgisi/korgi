"""Tests for stringified-JSON tolerance on tool args (src/tools/json_args.py).

Regression: models send list / dict args as JSON-encoded strings.
Validation is exercised through pydantic-ai's own tool
validator — the exact path `_execute_function_tool_call` takes — so the
tests cover what the model actually sends, not just the helper.
"""

from __future__ import annotations

import json
import unittest
from typing import Annotated, Any

from pydantic import Field, TypeAdapter, ValidationError
from pydantic_ai import Tool

from src.tools.generic_http_fetch import generic_http_fetch
from src.tools.json_args import decode_json_arg, json_dict_arg, json_list_arg


def _validator(fn: Any):
    return Tool(fn).function_schema.validator


class TestOtherToolArgs(unittest.TestCase):
    def test_generic_http_fetch_headers_string(self) -> None:
        args = _validator(generic_http_fetch).validate_json(
            json.dumps(
                {
                    "url": "https://example.com",
                    "headers": '{"Accept": "application/json"}',
                }
            )
        )
        self.assertEqual(args["headers"], {"Accept": "application/json"})


class TestDecodeJsonArg(unittest.TestCase):
    def test_passes_through_non_strings(self) -> None:
        value = [1, 2]
        self.assertIs(decode_json_arg(value, expected=list), value)
        self.assertIsNone(decode_json_arg(None, expected=list))

    def test_double_encoded(self) -> None:
        encoded = json.dumps(
            json.dumps(["Оренбург"], ensure_ascii=False), ensure_ascii=False
        )
        self.assertEqual(decode_json_arg(encoded, expected=list), ["Оренбург"])

    def test_bytes(self) -> None:
        self.assertEqual(decode_json_arg('["я"]'.encode(), expected=list), ["я"])

    def test_wrapper_only_unwrapped_for_configured_key(self) -> None:
        self.assertEqual(
            decode_json_arg('{"other": [1]}', expected=list, wrapper_keys=("blocks",)),
            {"other": [1]},
        )

    def test_adapters(self) -> None:
        lst = TypeAdapter(Annotated[list[int], json_list_arg(), Field(min_length=1)])
        self.assertEqual(lst.validate_python(" [1, 2] "), [1, 2])
        with self.assertRaises(ValidationError):
            lst.validate_python("not json")
        dct = TypeAdapter(Annotated[dict[str, int], json_dict_arg()])
        self.assertEqual(dct.validate_python('{"a": 1}'), {"a": 1})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
