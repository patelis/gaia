from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State schema for the GAIA agent graph.

    Attributes:
        messages: Conversation messages accumulated via ``add_messages``.
        task_id: GAIA task identifier for the current question.
        file_name: Attached file name (empty string when no file is attached).
        file_path: Local path to the downloaded attachment (empty if unavailable).
        file_error: Error message if downloading the attachment failed.
        final_answer: Formatted final answer produced by the formatter node.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    task_id: str
    file_name: str
    file_path: str
    file_error: str
    final_answer: str
