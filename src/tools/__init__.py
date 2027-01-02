from src.tools.artifact import artifact_create, artifact_read, artifact_update
from src.tools.bots import ask_bot, hand_off_to_bot, list_bots
from src.tools.calculator import calculate
from src.tools.clock import get_current_datetime
from src.tools.create_file import create_file
from src.tools.generic_http_fetch import generic_http_fetch
from src.tools.get_chat_message import get_chat_message
from src.tools.goal_complete import goal_complete
from src.tools.mcp import mcp_call_tool, mcp_search_tools
from src.tools.memory import memory
from src.tools.question import question
from src.tools.read_tool_output import read_tool_output
from src.tools.retrieve_attachment import retrieve_attachment
from src.tools.routines import routine
from src.tools.schedule_follow_up import schedule_follow_up
from src.tools.search_chats import search_chats
from src.tools.task import task
from src.tools.todo import todo_read, todo_write
from src.tools.ui_prompt import ui_prompt

CHAT_TOOLS = [
    calculate,
    get_current_datetime,
    generic_http_fetch,
    memory,
    question,
    ui_prompt,
    routine,
    schedule_follow_up,
    search_chats,
    get_chat_message,
    read_tool_output,
    retrieve_attachment,
    task,
    todo_write,
    todo_read,
    artifact_create,
    artifact_update,
    artifact_read,
    create_file,
    list_bots,
    ask_bot,
    hand_off_to_bot,
    goal_complete,
    mcp_search_tools,
    mcp_call_tool,
]
