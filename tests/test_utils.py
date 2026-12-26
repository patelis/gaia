"""Tests for pure helpers in gaia/utils.py and AgentState in gaia/states.py."""
from pathlib import Path

import pytest

import gaia.utils as utils_mod
from gaia.states import AgentState
from gaia.utils import (
    _FINAL_ANSWER_RE,
    download_task_file,
    extract_final_answer,
    extract_youtube_id,
    get_hf_token,
    load_config,
)


VID = "dQw4w9WgXcQ"


class TestExtractYoutubeId:
    @pytest.mark.parametrize("url", [
        f"https://www.youtube.com/watch?v={VID}",
        f"https://youtu.be/{VID}",
        f"https://www.youtube.com/embed/{VID}",
        f"https://www.youtube.com/v/{VID}",
        f"https://www.youtube.com/shorts/{VID}",
        f"http://youtube.com/watch?v={VID}&t=42s",
    ])
    def test_extracts_from_url_forms(self, url):
        assert extract_youtube_id(url) == VID

    def test_bare_id(self):
        assert extract_youtube_id(VID) == VID

    def test_bare_id_with_whitespace(self):
        assert extract_youtube_id(f"  {VID}  ") == VID

    def test_non_youtube_url_returns_none(self):
        assert extract_youtube_id("https://example.com/some/path") is None

    def test_too_short_string_returns_none(self):
        assert extract_youtube_id("abc") is None

    def test_too_long_string_returns_none(self):
        assert extract_youtube_id("abcdefghijklm") is None  # 13 chars, no URL

    def test_empty_string_returns_none(self):
        assert extract_youtube_id("") is None


class TestExtractFinalAnswer:
    def test_simple_value(self):
        assert extract_final_answer("FINAL ANSWER: 42") == "42"

    def test_value_after_reasoning(self):
        out = extract_final_answer("Step 1: think.\nStep 2: decide.\nFINAL ANSWER: Paris")
        assert out == "Paris"

    def test_case_insensitive(self):
        assert extract_final_answer("final answer: paris") == "paris"
        assert extract_final_answer("Final Answer: Paris") == "Paris"

    def test_comma_separated_list(self):
        out = extract_final_answer("FINAL ANSWER: Pitcher Before, Pitcher After")
        assert out == "Pitcher Before, Pitcher After"

    def test_dotall_captures_multiline_tail(self):
        out = extract_final_answer("FINAL ANSWER: line1\nline2")
        assert out == "line1\nline2"

    def test_strips_markdown_bold_and_quotes(self):
        assert extract_final_answer("FINAL ANSWER: **Paris**") == "Paris"
        assert extract_final_answer("**FINAL ANSWER:** **42**") == "42"
        assert extract_final_answer('FINAL ANSWER: "Paris"') == "Paris"
        assert extract_final_answer("FINAL ANSWER: '42'") == "42"
        assert extract_final_answer("FINAL ANSWER: `100`") == "100"

    def test_no_marker_returns_empty_string(self):
        assert extract_final_answer("  just some reasoning text  ") == ""

    def test_none_input(self):
        assert extract_final_answer(None) == ""

    def test_empty_string(self):
        assert extract_final_answer("") == ""

    def test_regex_compiled_correctly(self):
        assert _FINAL_ANSWER_RE.search("FINAL ANSWER: x") is not None
        assert _FINAL_ANSWER_RE.search("no marker here") is None


class TestLoadConfig:
    def test_default_load_config_is_cwd_independent(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        cfg = load_config()
        assert isinstance(cfg, dict)
        assert "models" in cfg

    def test_load_config_custom_path(self, tmp_path):
        custom = tmp_path / "custom.yaml"
        custom.write_text("graph:\n  recursion_limit: 12\n", encoding="utf-8")
        cfg = load_config(custom)
        assert cfg == {"graph": {"recursion_limit": 12}}


class TestGetHfToken:
    def test_prefers_hf_inference_key(self, monkeypatch):
        monkeypatch.setenv("HF_INFERENCE_KEY", "infer-token")
        monkeypatch.setenv("HF_TOKEN", "hf-token")
        assert get_hf_token() == "infer-token"

    def test_falls_back_to_hf_token(self, monkeypatch):
        monkeypatch.delenv("HF_INFERENCE_KEY", raising=False)
        monkeypatch.setenv("HF_TOKEN", "hf-token")
        assert get_hf_token() == "hf-token"

    def test_empty_inference_key_falls_back_to_hf_token(self, monkeypatch):
        monkeypatch.setenv("HF_INFERENCE_KEY", "")
        monkeypatch.setenv("HF_TOKEN", "hf-token")
        assert get_hf_token() == "hf-token"

    def test_returns_none_when_unset(self, monkeypatch):
        monkeypatch.delenv("HF_INFERENCE_KEY", raising=False)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        assert get_hf_token() is None


class TestDownloadTaskFileLocalDir:
    def test_uses_local_files_dir_by_task_subdir_without_http(self, requests_mock, tmp_path):
        local_dir = tmp_path / "offline_files"
        (local_dir / "task-42").mkdir(parents=True)
        (local_dir / "task-42" / "data.csv").write_bytes(b"a,b\n1,2\n")

        cache_dir = tmp_path / "cache"
        requests_mock.get("https://api.example.com/files/task-42", status_code=500)

        local_path, err = download_task_file(
            task_id="task-42",
            file_name="data.csv",
            base_url="https://api.example.com",
            files_dir=str(cache_dir),
            local_files_dir=local_dir,
        )
        assert err == ""
        assert local_path == str(cache_dir / "task-42" / "data.csv")
        assert Path(local_path).read_bytes() == b"a,b\n1,2\n"
        assert requests_mock.call_count == 0

    def test_uses_local_files_dir_flat_layout_without_http(self, requests_mock, tmp_path):
        local_dir = tmp_path / "flat_files"
        local_dir.mkdir(parents=True)
        (local_dir / "sample.txt").write_bytes(b"offline content")

        cache_dir = tmp_path / "cache"
        local_path, err = download_task_file(
            task_id="task-99",
            file_name="sample.txt",
            base_url="https://api.example.com",
            files_dir=str(cache_dir),
            local_files_dir=local_dir,
        )
        assert err == ""
        assert Path(local_path).read_bytes() == b"offline content"
        assert requests_mock.call_count == 0

    def test_falls_back_to_http_when_missing_in_local_dir(self, requests_mock, tmp_path):
        local_dir = tmp_path / "empty_offline"
        local_dir.mkdir(parents=True)
        cache_dir = tmp_path / "cache"

        requests_mock.get("https://api.example.com/files/task-7", content=b"remote bytes")
        local_path, err = download_task_file(
            task_id="task-7",
            file_name="remote.txt",
            base_url="https://api.example.com",
            files_dir=str(cache_dir),
            local_files_dir=local_dir,
        )
        assert err == ""
        assert Path(local_path).read_bytes() == b"remote bytes"
        assert requests_mock.call_count == 1


class TestModuleSurfaceAndState:
    def test_removed_helpers_not_present_in_utils(self):
        assert not hasattr(utils_mod, "init_bm25_index")
        assert not hasattr(utils_mod, "reciprocal_rank_fusion")

    def test_agent_state_annotations(self):
        keys = set(AgentState.__annotations__.keys())
        assert keys == {
            "messages",
            "task_id",
            "file_name",
            "file_path",
            "file_error",
            "final_answer",
        }

