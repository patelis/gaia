"""LangGraph agent factory for the GAIA benchmark solver.

Implements a lazy 4-node graph:
    START -> file_downloader_node -> processor_node <-> ToolNode -> formatter_node -> END

All configuration loading, prompt loading, tool assembly, and LLM client
instantiation occur inside ``build_agent()`` so importing this module has zero
side effects.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from gaia.states import AgentState
from gaia.tools import get_tools
from gaia.utils import (
    _FINAL_ANSWER_RE,
    download_task_file,
    extract_final_answer,
    get_hf_token,
    load_config,
    load_prompt,
)

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FILE_UNAVAILABLE_PREFIX = "[FILE UNAVAILABLE]"
_MAX_FORMATTER_RETRY_CHARS = 200


def _strip_think_blocks(text: str) -> str:
    """Remove any ``<think>...</think>`` reasoning blocks from model output."""
    if not text:
        return ""
    return _THINK_BLOCK_RE.sub("", text).strip()


def _apply_thinking_directive(prompt: str, thinking_enabled: bool) -> str:
    """Append ``/no_think`` when model thinking mode is disabled."""
    return prompt if thinking_enabled else f"{prompt}\n/no_think"


@tool
def emit_final_answer(answer: str) -> str:
    """Emit the final answer to the GAIA question in strict exact-match format.

    Args:
        answer: The raw answer value only.
            Numbers: plain digits, no commas, no units, no symbols (write '1000000', not '1,000,000' or '$50').
            Strings: no articles ('a', 'an', 'the'), no markdown, no surrounding quotes, no trailing punctuation.
            Lists: comma-separated in the order requested by the question.
    """
    return answer


def make_file_downloader_node(
    config: dict[str, Any],
    local_files_dir: str | Path | None = None,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the file downloader graph node."""
    api_cfg = config.get("api", {})
    base_url = api_cfg.get("base_url", "https://agents-course-unit4-scoring.hf.space")
    files_dir = api_cfg.get("files_dir", "./data/task_files")

    def file_downloader_node(state: AgentState) -> dict[str, Any]:
        file_name = (state.get("file_name") or "").strip()
        task_id = (state.get("task_id") or "").strip()

        if not file_name or not task_id:
            return {"file_path": "", "file_error": ""}

        local_path, err = download_task_file(
            task_id=task_id,
            file_name=file_name,
            base_url=base_url,
            files_dir=files_dir,
            local_files_dir=local_files_dir,
        )
        if local_path:
            logger.info("Downloaded task file %s -> %s", file_name, local_path)
            return {"file_path": local_path, "file_error": ""}

        error_msg = err or f"Unable to download '{file_name}' for task '{task_id}'."
        logger.warning(
            "File download failed for task %s (%s): %s", task_id, file_name, error_msg
        )
        notice = HumanMessage(
            content=(
                f"{_FILE_UNAVAILABLE_PREFIX} The attached file '{file_name}' for task "
                f"'{task_id}' could not be downloaded ({error_msg}). Do not attempt to "
                f"re-download or fabricate its contents. If the question cannot be "
                f"answered without this file, reply with: FINAL ANSWER: unknown"
            )
        )
        return {
            "file_path": "",
            "file_error": error_msg,
            "messages": [notice],
        }

    return file_downloader_node


def make_processor_node(
    agent_with_tools: Any,
    system_prompt_content: str,
    thinking_enabled: bool,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the main tool-calling solver node."""
    system_msg = SystemMessage(
        content=_apply_thinking_directive(system_prompt_content, thinking_enabled)
    )

    def processor_node(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        task_id = state.get("task_id", "")
        file_name = (state.get("file_name") or "").strip()
        file_path = (state.get("file_path") or "").strip()
        file_error = (state.get("file_error") or "").strip()

        full_messages: list[Any] = [system_msg]

        if file_name:
            if file_path:
                full_messages.append(
                    HumanMessage(
                        content=(
                            f"Note: A file named '{file_name}' is associated with this "
                            f"question. It is available at local path: {file_path}"
                        )
                    )
                )
            else:
                has_notice = any(
                    _FILE_UNAVAILABLE_PREFIX in str(getattr(m, "content", ""))
                    for m in messages
                )
                if not has_notice:
                    detail = f" ({file_error})" if file_error else ""
                    full_messages.append(
                        HumanMessage(
                            content=(
                                f"{_FILE_UNAVAILABLE_PREFIX} The attached file "
                                f"'{file_name}' could not be downloaded{detail}. "
                                f"If the question cannot be answered without this file, "
                                f"reply with: FINAL ANSWER: unknown"
                            )
                        )
                    )

        full_messages.extend(messages)

        try:
            response = agent_with_tools.invoke(full_messages)
            if isinstance(getattr(response, "content", None), str) and (
                "<think>" in response.content.lower()
            ):
                cleaned = _strip_think_blocks(response.content)
                if hasattr(response, "model_copy"):
                    response = response.model_copy(update={"content": cleaned})
                else:
                    response = AIMessage(
                        content=cleaned,
                        tool_calls=getattr(response, "tool_calls", []) or [],
                    )
        except Exception as e:
            logger.exception("Processor LLM error for task %s: %s", task_id, e)
            response = AIMessage(content="")

        return {"messages": [response]}

    return processor_node


def make_formatter_node(
    agent_llm: Any,
    formatter_llm: Any,
    thinking_enabled: bool,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create the 3-tier constrained answer-formatting node."""
    tier1_system = SystemMessage(
        content=_apply_thinking_directive(
            "You extract the final answer from an agent's reasoning and apply the GAIA "
            "formatting rules exactly. You MUST call the `emit_final_answer` tool with "
            "the extracted value. If the agent never produced an answer, call it with an "
            "empty string.",
            thinking_enabled,
        )
    )
    tier2_system = SystemMessage(
        content=_apply_thinking_directive(
            "Extract ONLY the final answer value from the agent's reasoning. "
            "Respond with the value alone — no prose, no labels, no quotes, no markdown. "
            "If the agent could not determine an answer, respond with an empty string.",
            thinking_enabled,
        )
    )

    def formatter_node(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        if not messages:
            return {"final_answer": ""}

        question = ""
        for msg in messages:
            if isinstance(msg, HumanMessage) and not str(msg.content).startswith(
                _FILE_UNAVAILABLE_PREFIX
            ):
                question = str(msg.content)
                break

        raw_solver_output = str(getattr(messages[-1], "content", "") or "")
        solver_output = _strip_think_blocks(raw_solver_output)

        # Tier 1: Constrained tool call (`emit_final_answer`)
        tier1_prompt = [
            tier1_system,
            HumanMessage(
                content=(
                    f"Question:\n{question}\n\n"
                    f"Agent reasoning and conclusion:\n{solver_output}\n\n"
                    "Extract the final answer and call emit_final_answer."
                )
            ),
        ]
        try:
            result = formatter_llm.invoke(tier1_prompt)
            for tc in getattr(result, "tool_calls", None) or []:
                if tc.get("name") == "emit_final_answer":
                    return {
                        "final_answer": str(tc.get("args", {}).get("answer", "")).strip()
                    }
            # Model responded with text instead of invoking the tool.
            text_candidate = _strip_think_blocks(
                str(getattr(result, "content", "") or "")
            )
            extracted = extract_final_answer(text_candidate)
            if extracted:
                return {"final_answer": extracted}
        except Exception as e:
            logger.warning("Formatter Tier 1 error: %s", e)

        # Tier 2: Bounded plain-text retry (<= 200 chars)
        tier2_prompt = [
            tier2_system,
            HumanMessage(
                content=(
                    f"Question:\n{question}\n\n"
                    f"Agent reasoning and conclusion:\n{solver_output}\n\n"
                    "Final answer value only:"
                )
            ),
        ]
        try:
            retry = agent_llm.invoke(tier2_prompt)
            candidate = _strip_think_blocks(str(getattr(retry, "content", "") or ""))
            if _FINAL_ANSWER_RE.search(candidate):
                candidate = extract_final_answer(candidate)
            if candidate and len(candidate) <= _MAX_FORMATTER_RETRY_CHARS:
                return {"final_answer": candidate}
        except Exception as e:
            logger.warning("Formatter Tier 2 error: %s", e)

        # Tier 3: Strict regex fallback (only trusts an explicit FINAL ANSWER marker)
        if _FINAL_ANSWER_RE.search(solver_output):
            return {"final_answer": extract_final_answer(solver_output)}
        return {"final_answer": ""}

    return formatter_node


def build_agent(
    config_path: str | Path | None = None,
    local_files_dir: str | Path | None = None,
):
    """Build and compile the GAIA LangGraph agent lazily."""
    load_dotenv()
    config = load_config(config_path)

    llm_cfg = config["models"]["llm"]
    llm_params = llm_cfg.get("parameters", {})
    thinking_enabled = bool(llm_params.get("thinking_enabled", False))

    endpoint = HuggingFaceEndpoint(
        repo_id=llm_cfg["model_name"],
        temperature=llm_params.get("temperature", 0.6),
        repetition_penalty=llm_params.get("repetition_penalty", 1.0),
        provider=llm_params.get("provider", "auto"),
        timeout=llm_params.get("timeout", 300),
        max_new_tokens=llm_params.get("max_new_tokens", 4096),
        huggingfacehub_api_token=get_hf_token(),
    )

    agent_llm = ChatHuggingFace(llm=endpoint)
    tools = get_tools()
    agent_with_tools = agent_llm.bind_tools(tools)
    formatter_llm = agent_llm.bind_tools(
        [emit_final_answer], tool_choice="emit_final_answer"
    )

    system_prompt = load_prompt(str(_PROMPTS_DIR / "prompt.yaml"))

    file_downloader_node = make_file_downloader_node(
        config=config, local_files_dir=local_files_dir
    )
    processor_node = make_processor_node(
        agent_with_tools=agent_with_tools,
        system_prompt_content=str(system_prompt.content),
        thinking_enabled=thinking_enabled,
    )
    formatter_node = make_formatter_node(
        agent_llm=agent_llm,
        formatter_llm=formatter_llm,
        thinking_enabled=thinking_enabled,
    )

    workflow = StateGraph(AgentState)
    workflow.add_node("file_downloader_node", file_downloader_node)
    workflow.add_node("processor_node", processor_node)
    workflow.add_node("tools", ToolNode(tools))
    workflow.add_node("formatter_node", formatter_node)

    workflow.add_edge(START, "file_downloader_node")
    workflow.add_edge("file_downloader_node", "processor_node")
    workflow.add_conditional_edges(
        "processor_node",
        tools_condition,
        {"tools": "tools", END: "formatter_node"},
    )
    workflow.add_edge("tools", "processor_node")
    workflow.add_edge("formatter_node", END)

    compiled = workflow.compile()
    recursion_limit = config.get("graph", {}).get("recursion_limit", 30)
    return compiled.with_config({"recursion_limit": recursion_limit})


# Public factory alias
agent_graph = build_agent
