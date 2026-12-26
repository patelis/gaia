"""Unit tests for gaia.agent, BasicAgent & streaming UI in app.py, and eval harness.

All LLM, download, HTTP, and tool dependencies are mocked — zero live API calls.
"""

from __future__ import annotations

import importlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


# ============================================
# 1. Lazy import guarantee
# ============================================

def test_importing_gaia_agent_has_zero_eager_init():
    """Importing gaia.agent must not load config, prompts, tools, or LLM clients."""
    sys.modules.pop("gaia.agent", None)

    with (
        patch("langchain_huggingface.HuggingFaceEndpoint") as mock_endpoint,
        patch("langchain_huggingface.ChatHuggingFace") as mock_chat,
        patch("gaia.utils.load_config") as mock_load_config,
        patch("gaia.utils.load_prompt") as mock_load_prompt,
        patch("gaia.tools.get_tools") as mock_get_tools,
    ):
        agent_mod = importlib.import_module("gaia.agent")

    mock_endpoint.assert_not_called()
    mock_chat.assert_not_called()
    mock_load_config.assert_not_called()
    mock_load_prompt.assert_not_called()
    mock_get_tools.assert_not_called()
    assert agent_mod.agent_graph is agent_mod.build_agent


def test_build_agent_wires_qwen3_params_and_4_node_graph():
    """build_agent configures Qwen3 parameters lazily and compiles the 4-node graph."""
    from gaia import agent as agent_mod

    fake_cfg = {
        "models": {
            "llm": {
                "model_name": "Qwen/Qwen3-32B",
                "parameters": {
                    "temperature": 0.6,
                    "repetition_penalty": 1.0,
                    "provider": "auto",
                    "thinking_enabled": False,
                    "timeout": 300,
                    "max_new_tokens": 4096,
                },
            }
        },
        "graph": {"recursion_limit": 30},
        "api": {
            "base_url": "https://agents-course-unit4-scoring.hf.space",
            "files_dir": "./data/task_files",
        },
    }

    fake_chat = MagicMock()
    fake_chat.bind_tools.return_value = MagicMock()

    with (
        patch.object(agent_mod, "load_dotenv"),
        patch.object(agent_mod, "load_config", return_value=fake_cfg),
        patch.object(agent_mod, "get_hf_token", return_value="hf_test_token"),
        patch.object(agent_mod, "get_tools", return_value=[]),
        patch.object(
            agent_mod,
            "load_prompt",
            return_value=SystemMessage(content="System prompt."),
        ),
        patch.object(agent_mod, "HuggingFaceEndpoint") as mock_endpoint,
        patch.object(agent_mod, "ChatHuggingFace", return_value=fake_chat),
    ):
        compiled = agent_mod.build_agent()

    mock_endpoint.assert_called_once_with(
        repo_id="Qwen/Qwen3-32B",
        temperature=0.6,
        repetition_penalty=1.0,
        provider="auto",
        timeout=300,
        max_new_tokens=4096,
        huggingfacehub_api_token="hf_test_token",
    )
    graph_nodes = set(compiled.get_graph().nodes.keys())
    assert {
        "file_downloader_node",
        "processor_node",
        "tools",
        "formatter_node",
    }.issubset(graph_nodes)


# ============================================
# 2. Processor node behavior
# ============================================

class TestProcessorNode:
    def test_applies_no_think_and_strips_think_blocks_preserving_tool_calls(self):
        from gaia.agent import make_processor_node

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(
            content="<think>internal trace</think>Calling tool now.",
            tool_calls=[{"name": "read_file", "args": {"file_path": "/tmp/a.txt"}, "id": "tc1"}],
        )

        node = make_processor_node(
            agent_with_tools=mock_llm,
            system_prompt_content="Base system prompt.",
            thinking_enabled=False,
        )
        out = node(
            {
                "messages": [HumanMessage(content="Read the file")],
                "task_id": "t1",
                "file_name": "a.txt",
                "file_path": "/tmp/a.txt",
                "file_error": "",
            }
        )

        sent = mock_llm.invoke.call_args[0][0]
        assert isinstance(sent[0], SystemMessage)
        assert sent[0].content.endswith("\n/no_think")
        assert any("/tmp/a.txt" in str(m.content) for m in sent[1:])

        msg = out["messages"][0]
        assert msg.content == "Calling tool now."
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0]["name"] == "read_file"

    def test_does_not_duplicate_file_unavailable_notice(self):
        from gaia.agent import make_processor_node

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="FINAL ANSWER: unknown")

        node = make_processor_node(
            agent_with_tools=mock_llm,
            system_prompt_content="Base prompt.",
            thinking_enabled=True,
        )
        notice = HumanMessage(
            content="[FILE UNAVAILABLE] The attached file 'x.pdf' could not be downloaded."
        )
        node(
            {
                "messages": [HumanMessage(content="Summarize x.pdf"), notice],
                "task_id": "t404",
                "file_name": "x.pdf",
                "file_path": "",
                "file_error": "HTTP 404",
            }
        )

        sent = mock_llm.invoke.call_args[0][0]
        unavailable_msgs = [
            m for m in sent if "[FILE UNAVAILABLE]" in str(getattr(m, "content", ""))
        ]
        assert len(unavailable_msgs) == 1


# ============================================
# 3. Formatter 3-tier cascade & /no_think
# ============================================

class TestFormatterNode:
    def test_tier1_tool_call_and_no_think_directive(self):
        from gaia.agent import make_formatter_node

        formatter_llm = MagicMock()
        formatter_llm.invoke.return_value = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "emit_final_answer",
                    "args": {"answer": "  42  "},
                    "id": "call_1",
                }
            ],
        )
        agent_llm = MagicMock()

        node = make_formatter_node(
            agent_llm=agent_llm, formatter_llm=formatter_llm, thinking_enabled=False
        )
        state = {
            "messages": [
                HumanMessage(content="What is 6 times 7?"),
                AIMessage(content="<think>6*7=42</think>FINAL ANSWER: 42"),
            ]
        }

        result = node(state)
        assert result == {"final_answer": "42"}
        agent_llm.invoke.assert_not_called()

        sent_messages = formatter_llm.invoke.call_args[0][0]
        assert isinstance(sent_messages[0], SystemMessage)
        assert sent_messages[0].content.endswith("\n/no_think")
        assert "<think>" not in sent_messages[1].content

    def test_tier1_omits_no_think_when_thinking_enabled(self):
        from gaia.agent import make_formatter_node

        formatter_llm = MagicMock()
        formatter_llm.invoke.return_value = AIMessage(
            content="",
            tool_calls=[
                {"name": "emit_final_answer", "args": {"answer": "Paris"}, "id": "c1"}
            ],
        )
        node = make_formatter_node(
            agent_llm=MagicMock(), formatter_llm=formatter_llm, thinking_enabled=True
        )
        res = node(
            {
                "messages": [
                    HumanMessage(content="Capital of France?"),
                    AIMessage(content="FINAL ANSWER: Paris"),
                ]
            }
        )
        assert res == {"final_answer": "Paris"}
        sent_messages = formatter_llm.invoke.call_args[0][0]
        assert "/no_think" not in sent_messages[0].content

    def test_tier2_plain_text_retry_with_no_think_on_tier1_failure(self):
        from gaia.agent import make_formatter_node

        formatter_llm = MagicMock()
        formatter_llm.invoke.side_effect = RuntimeError("tool_choice unsupported")
        agent_llm = MagicMock()
        agent_llm.invoke.return_value = AIMessage(content="<think>x</think>  1995  ")

        node = make_formatter_node(
            agent_llm=agent_llm, formatter_llm=formatter_llm, thinking_enabled=False
        )
        res = node(
            {
                "messages": [
                    HumanMessage(content="When was Python 1.2 released?"),
                    AIMessage(content="It was released in 1995."),
                ]
            }
        )
        assert res == {"final_answer": "1995"}
        retry_messages = agent_llm.invoke.call_args[0][0]
        assert retry_messages[0].content.endswith("\n/no_think")

    def test_tier2_rejects_overlong_text_and_falls_back_to_tier3_marker(self):
        from gaia.agent import make_formatter_node

        formatter_llm = MagicMock()
        formatter_llm.invoke.side_effect = RuntimeError("tier1 failed")
        agent_llm = MagicMock()
        agent_llm.invoke.return_value = AIMessage(content="A" * 250)

        node = make_formatter_node(
            agent_llm=agent_llm, formatter_llm=formatter_llm, thinking_enabled=False
        )
        res = node(
            {
                "messages": [
                    HumanMessage(content="Compute value"),
                    AIMessage(content="Long derivation...\nFINAL ANSWER: 314"),
                ]
            }
        )
        assert res == {"final_answer": "314"}

    def test_tier3_never_leaks_raw_reasoning_without_marker(self):
        from gaia.agent import make_formatter_node

        formatter_llm = MagicMock()
        formatter_llm.invoke.side_effect = RuntimeError("tier1 failed")
        agent_llm = MagicMock()
        agent_llm.invoke.side_effect = RuntimeError("tier2 failed")

        node = make_formatter_node(
            agent_llm=agent_llm, formatter_llm=formatter_llm, thinking_enabled=False
        )
        res = node(
            {
                "messages": [
                    HumanMessage(content="Compute value"),
                    AIMessage(
                        content="I searched everywhere and got confused without a marker."
                    ),
                ]
            }
        )
        assert res == {"final_answer": ""}


# ============================================
# 4. file_downloader_node 404 & success handling
# ============================================

class TestFileDownloaderNode:
    def test_skips_when_no_file_name(self):
        from gaia.agent import make_file_downloader_node

        node = make_file_downloader_node(
            config={"api": {"base_url": "https://example.test", "files_dir": "/tmp/f"}}
        )
        with patch("gaia.agent.download_task_file") as mock_dl:
            out = node({"task_id": "t1", "file_name": ""})
        mock_dl.assert_not_called()
        assert out == {"file_path": "", "file_error": ""}

    def test_404_sets_file_error_and_injects_unavailable_notice(self):
        from gaia.agent import make_file_downloader_node

        node = make_file_downloader_node(
            config={"api": {"base_url": "https://example.test", "files_dir": "/tmp/f"}},
            local_files_dir="/tmp/local_stage",
        )
        with patch(
            "gaia.agent.download_task_file",
            return_value=(None, "HTTP 404 from https://example.test/files/t404"),
        ) as mock_dl:
            out = node({"task_id": "t404", "file_name": "report.pdf"})

        mock_dl.assert_called_once_with(
            task_id="t404",
            file_name="report.pdf",
            base_url="https://example.test",
            files_dir="/tmp/f",
            local_files_dir="/tmp/local_stage",
        )
        assert out["file_path"] == ""
        assert "HTTP 404" in out["file_error"]
        assert len(out["messages"]) == 1
        assert isinstance(out["messages"][0], HumanMessage)
        assert "[FILE UNAVAILABLE]" in out["messages"][0].content
        assert "FINAL ANSWER: unknown" in out["messages"][0].content

    def test_download_success_sets_file_path(self):
        from gaia.agent import make_file_downloader_node

        node = make_file_downloader_node(
            config={"api": {"base_url": "https://example.test", "files_dir": "/tmp/f"}}
        )
        with patch(
            "gaia.agent.download_task_file",
            return_value=("/tmp/f/t1/data.xlsx", ""),
        ):
            out = node({"task_id": "t1", "file_name": "data.xlsx"})

        assert out == {"file_path": "/tmp/f/t1/data.xlsx", "file_error": ""}


# ============================================
# 5. BasicAgent & streaming run_and_submit_all
# ============================================

class TestBasicAgentAndApp:
    def test_fresh_store_per_call_and_clear_in_finally(self):
        import app

        fake_cfg = {
            "session_rag": {
                "threshold_chars": 4000,
                "chunk_size": 700,
                "chunk_overlap": 100,
            },
            "graph": {"recursion_limit": 30},
        }
        created_stores = []

        class TrackingStore:
            def __init__(self, threshold_chars=4000, chunk_size=700, chunk_overlap=100):
                self.threshold_chars = threshold_chars
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap
                self.cleared = False
                created_stores.append(self)

            def clear(self):
                self.cleared = True

        fake_graph = MagicMock()
        fake_graph.invoke.return_value = {
            "final_answer": "42",
            "messages": [AIMessage(content="FINAL ANSWER: 42")],
        }

        with (
            patch.object(app, "load_config", return_value=fake_cfg),
            patch.object(app, "build_agent", return_value=fake_graph) as mock_build,
            patch.object(app, "SessionDocStore", TrackingStore),
        ):
            agent = app.BasicAgent(local_files_dir="/tmp/eval_stage")
            mock_build.assert_not_called()

            ans1 = agent("Q1", task_id="task-1", file_name="")
            ans2 = agent("Q2", task_id="task-2", file_name="a.csv")

        assert ans1 == "42"
        assert ans2 == "42"
        mock_build.assert_called_once_with(
            config_path=None, local_files_dir="/tmp/eval_stage"
        )
        assert len(created_stores) == 2
        assert created_stores[0] is not created_stores[1]
        assert created_stores[0].cleared is True
        assert created_stores[1].cleared is True

        first_call_kwargs = fake_graph.invoke.call_args_list[0].kwargs
        assert first_call_kwargs["config"]["configurable"]["session_store"] is created_stores[0]
        assert first_call_kwargs["config"]["recursion_limit"] == 30

    def test_store_cleared_even_when_invoke_raises(self):
        import app

        fake_cfg = {"session_rag": {}, "graph": {"recursion_limit": 25}}
        created_stores = []

        class TrackingStore:
            def __init__(self, **kwargs):
                self.cleared = False
                created_stores.append(self)

            def clear(self):
                self.cleared = True

        fake_graph = MagicMock()
        fake_graph.invoke.side_effect = RuntimeError("graph boom")

        with (
            patch.object(app, "load_config", return_value=fake_cfg),
            patch.object(app, "build_agent", return_value=fake_graph),
            patch.object(app, "SessionDocStore", TrackingStore),
        ):
            agent = app.BasicAgent()
            with pytest.raises(RuntimeError, match="graph boom"):
                agent("Q1", task_id="task-err")

        assert len(created_stores) == 1
        assert created_stores[0].cleared is True

    def test_empty_final_answer_falls_back_to_unknown_not_raw_reasoning(self):
        import app

        fake_cfg = {"session_rag": {}, "graph": {"recursion_limit": 30}}
        fake_graph = MagicMock()
        fake_graph.invoke.return_value = {
            "final_answer": "",
            "messages": [
                AIMessage(content="Long raw reasoning without any final marker.")
            ],
        }

        with (
            patch.object(app, "load_config", return_value=fake_cfg),
            patch.object(app, "build_agent", return_value=fake_graph),
            patch.object(app, "SessionDocStore", MagicMock()),
        ):
            agent = app.BasicAgent()
            ans = agent("Unanswerable question", task_id="t-empty")

        assert ans == "unknown"

    def test_run_and_submit_all_is_streaming_generator(self):
        import app

        assert inspect.isgeneratorfunction(app.run_and_submit_all)

        # Unauthenticated profile yields login prompt
        unauth_updates = list(app.run_and_submit_all(None))
        assert len(unauth_updates) == 1
        assert "Login" in unauth_updates[0][0]

        # Authenticated streaming run across 2 questions
        mock_get_resp = MagicMock()
        mock_get_resp.json.return_value = [
            {"task_id": "t1", "question": "Q1", "file_name": ""},
            {"task_id": "t2", "question": "Q2", "file_name": ""},
        ]
        mock_post_resp = MagicMock()
        mock_post_resp.json.return_value = {
            "username": "tester",
            "score": 100.0,
            "correct_count": 2,
            "total_attempted": 2,
            "message": "ok",
        }
        fake_agent = MagicMock(side_effect=["A1", "A2"])

        with (
            patch.object(app, "BasicAgent", return_value=fake_agent),
            patch.object(app.requests, "get", return_value=mock_get_resp),
            patch.object(app.requests, "post", return_value=mock_post_resp),
        ):
            updates = list(app.run_and_submit_all(SimpleNamespace(username="tester")))

        assert len(updates) >= 6
        final_status, final_df = updates[-1]
        assert "Submission Successful!" in final_status
        assert isinstance(final_df, pd.DataFrame)
        assert list(final_df["Submitted Answer"]) == ["A1", "A2"]


# ============================================
# 6. Offline eval scorer, staging, and reports
# ============================================

def test_gaia_question_scorer_and_isolated_staging(tmp_path: Path):
    from eval.run_local_eval import (
        question_scorer,
        stage_raw_attachments,
        write_reports,
    )

    assert question_scorer("$1,250.00", "1250") is True
    assert question_scorer("42%", "42") is True
    assert question_scorer("New York!", "new york") is True
    assert question_scorer("apple, banana, cherry", "Apple, Banana, Cherry") is True
    assert question_scorer("1,000", "999") is False
    assert question_scorer("a, b", "a, b, c") is False

    # Verify attachment staging copies ONLY the raw file, never metadata
    source_dir = tmp_path / "hf_snapshot"
    source_dir.mkdir()
    raw_file = source_dir / "sample.csv"
    raw_file.write_text("col\n1\n", encoding="utf-8")
    (source_dir / "metadata.jsonl").write_text('{"Final answer": "secret"}\n', encoding="utf-8")

    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    staged_count = stage_raw_attachments(
        [
            {
                "task_id": "task-123",
                "question": "Sum col",
                "file_name": "sample.csv",
                "source_file_path": str(raw_file),
                "ground_truth": "1",
            }
        ],
        staging_dir,
    )
    assert staged_count == 1
    assert (staging_dir / "task-123" / "sample.csv").is_file()
    assert not list(staging_dir.rglob("metadata.jsonl"))

    # Verify JSON + Markdown reports
    json_path, md_path = write_reports(
        cache_dir=tmp_path / "reports",
        results=[
            {
                "task_id": "task-123",
                "question": "Sum col",
                "file_name": "sample.csv",
                "predicted": "1",
                "ground_truth": "1",
                "correct": True,
                "latency_s": 1.2,
                "error": "",
            }
        ],
        elapsed_seconds=1.2,
        metadata={"limit": 1},
    )
    report_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert report_data["passed"] == 1
    assert report_data["accuracy_pct"] == 100.0
    assert "| 1 | `task-123` |" in md_path.read_text(encoding="utf-8")
