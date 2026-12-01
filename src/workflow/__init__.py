"""
Single-step chat workflow:
1. chat — streams the user-facing answer using the tool-capable chat agent

Public entry point: `workflow_sse_source`, which mirrors the contract of the
old single-agent `agent_sse_source` (yields raw AI-SDK SSE payload strings).
"""

from src.workflow.runner import workflow_sse_source

__all__ = ["workflow_sse_source"]
