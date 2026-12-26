"""Tests for file readers, dispatcher routing, lazy multimodal clients, and tool roster."""
import importlib
import sys
import types
import zipfile
from unittest.mock import MagicMock

import openpyxl
import pytest
from langchain_core.tools import BaseTool
from pptx import Presentation
from pptx.util import Inches

import gaia.tools as tools_pkg
import gaia.tools.files as files_mod
import gaia.tools.media as media_mod
from gaia.session_rag import SessionDocStore
from gaia.tools.dispatcher import read_file
from gaia.tools.files import extract_zip, read_csv, read_excel, read_pptx, read_text_file


class TestFilesHelpersContract:
    def test_helpers_are_plain_functions_not_tools(self):
        for name in (
            "read_pdf",
            "read_docx",
            "read_pptx",
            "read_text_file",
            "read_csv",
            "read_excel",
            "extract_zip",
        ):
            fn = getattr(files_mod, name)
            assert callable(fn)
            assert not isinstance(fn, BaseTool)

    def test_dropped_readers_not_present(self):
        assert not hasattr(files_mod, "read_pdb")
        assert not hasattr(files_mod, "read_jsonld")
        assert not hasattr(files_mod, "read_python_file")


class TestReadExcel:
    def _make_workbook(self, path):
        wb = openpyxl.Workbook()
        ws1 = wb.active
        ws1.title = "Sales"
        ws1.append(["Product", "Units", "Revenue"])
        ws1.append(["Widget", 10, 100.5])
        ws1.append(["Gadget", 25, 250.0])

        ws2 = wb.create_sheet("Summary")
        ws2.append(["Metric", "Value"])
        ws2.append(["TotalRevenue", 350.5])
        wb.save(path)

    def test_defaults_to_first_sheet_and_lists_all_sheets(self, tmp_path):
        xlsx_path = tmp_path / "report.xlsx"
        self._make_workbook(xlsx_path)

        out = read_excel(str(xlsx_path))
        assert "Available sheets: ['Sales', 'Summary']" in out
        assert "Sheet 'Sales'" in out
        assert "Widget" in out
        assert "Gadget" in out

    def test_selects_named_sheet(self, tmp_path):
        xlsx_path = tmp_path / "report.xlsx"
        self._make_workbook(xlsx_path)

        out = read_excel(str(xlsx_path), sheet_name="Summary")
        assert "Sheet 'Summary'" in out
        assert "TotalRevenue" in out
        assert "350.5" in out

    def test_invalid_sheet_name_reports_available_sheets(self, tmp_path):
        xlsx_path = tmp_path / "report.xlsx"
        self._make_workbook(xlsx_path)

        out = read_excel(str(xlsx_path), sheet_name="NonExistent")
        assert out.startswith("[read_excel]")
        assert "Sales" in out
        assert "Summary" in out


class TestReadCsv:
    def test_small_csv_does_not_duplicate_rows(self, tmp_path):
        csv_path = tmp_path / "small.csv"
        csv_path.write_text(
            "name,score\nAlphaRow,99\nMiddleUniqueRow,90\nZetaRow,88\n",
            encoding="utf-8",
        )

        out = read_csv(str(csv_path))
        assert "3 rows, 2 columns" in out
        assert "Data (all 3 rows):" in out
        assert "Data (first " not in out
        assert "Complete data:" not in out
        data_section = out.split("Data (all 3 rows):", 1)[1]
        assert data_section.count("AlphaRow") == 1
        assert data_section.count("MiddleUniqueRow") == 1
        assert data_section.count("ZetaRow") == 1
        assert out.count("MiddleUniqueRow") == 1

    def test_large_csv_caps_preview_at_50_rows(self, tmp_path):
        csv_path = tmp_path / "large.csv"
        rows = ["id,label"] + [f"{i},row_{i}" for i in range(80)]
        csv_path.write_text("\n".join(rows), encoding="utf-8")

        out = read_csv(str(csv_path))
        assert "80 rows, 2 columns" in out
        assert "first 50 of 80 rows" in out
        assert "row_0" in out
        assert "row_79" not in out


class TestReadPptx:
    def test_extracts_slide_text_tables_and_speaker_notes(self, tmp_path):
        pptx_path = tmp_path / "deck.pptx"
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[5])
        slide.shapes.title.text = "Quarterly Review"

        table_shape = slide.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1.5))
        table = table_shape.table
        table.cell(0, 0).text = "Region"
        table.cell(0, 1).text = "Growth"
        table.cell(1, 0).text = "EMEA"
        table.cell(1, 1).text = "18%"

        notes_slide = slide.notes_slide
        notes_slide.notes_text_frame.text = "Remind audience about Q4 pipeline."
        prs.save(pptx_path)

        out = read_pptx(str(pptx_path))
        assert "--- Slide 1 ---" in out
        assert "Quarterly Review" in out
        assert "[Table]" in out
        assert "Region | Growth" in out
        assert "EMEA | 18%" in out
        assert "[Speaker Notes]" in out
        assert "Remind audience about Q4 pipeline." in out


class TestExtractZip:
    def test_extracts_safe_archive(self, tmp_path):
        zip_path = tmp_path / "bundle.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("notes.txt", "hello archive")
            zf.writestr("sub/data.csv", "a,b\n1,2\n")

        out = extract_zip(str(zip_path))
        assert "ZIP Archive extracted to:" in out
        assert "notes.txt" in out
        assert "data.csv" in out
        assert (tmp_path / "bundle" / "notes.txt").read_text(encoding="utf-8") == "hello archive"

    @pytest.mark.parametrize("bad_name", ["../escaped.txt", "/tmp/abs_escape.txt", "nested/../../escaped.txt"])
    def test_rejects_zip_slip_traversal(self, tmp_path, bad_name):
        zip_path = tmp_path / "malicious.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("safe.txt", "ok")
            zf.writestr(bad_name, "pwned")

        out = extract_zip(str(zip_path))
        assert out.startswith("[extract_zip] unsafe archive member rejected")
        assert not (tmp_path / "escaped.txt").exists()
        assert not (tmp_path / "malicious").exists()


class TestReadFileDispatcher:
    @pytest.mark.parametrize("ext", [".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"])
    def test_image_returns_analyze_image_guidance(self, ext):
        path = f"/tmp/diagram{ext}"
        out = read_file.invoke({"file_path": path})
        assert "analyze_image" in out
        assert path in out

    def test_tabular_files_bypass_session_rag(self, tmp_path):
        csv_path = tmp_path / "wide.csv"
        rows = ["id,description"] + [f"{i},{'alpha ' * 25}" for i in range(40)]
        csv_path.write_text("\n".join(rows), encoding="utf-8")

        store = SessionDocStore(threshold_chars=500)
        out = read_file.invoke(
            {"file_path": str(csv_path)},
            config={"configurable": {"session_store": store}},
        )
        assert "CSV File — 40 rows, 2 columns" in out
        assert "search_session_docs" not in out

    def test_excel_sheet_name_passes_through_dispatcher(self, tmp_path):
        xlsx_path = tmp_path / "multi.xlsx"
        wb = openpyxl.Workbook()
        wb.active.title = "First"
        wb.active.append(["A"])
        wb.active.append([1])
        ws2 = wb.create_sheet("Second")
        ws2.append(["Key", "Val"])
        ws2.append(["Target", 777])
        wb.save(xlsx_path)

        out = read_file.invoke({"file_path": str(xlsx_path), "sheet_name": "Second"})
        assert "Sheet 'Second'" in out
        assert "777" in out

    def test_long_text_and_json_array_pipe_through_session_rag(self, tmp_path):
        json_path = tmp_path / "records.json"
        payload = "[" + ", ".join(f'{{"id": {i}, "text": "record entry number {i}"}}' for i in range(250)) + "]"
        json_path.write_text(payload, encoding="utf-8")

        store = SessionDocStore(threshold_chars=1000)
        out = read_file.invoke(
            {"file_path": str(json_path)},
            config={"configurable": {"session_store": store}},
        )
        assert "search_session_docs" in out
        hits = store.search("record entry number 240")
        assert "240" in hits

    def test_audio_routes_to_transcribe_audio(self, tmp_path, monkeypatch):
        audio_path = tmp_path / "clip.mp3"
        audio_path.write_bytes(b"fake-mp3")

        monkeypatch.setattr(
            "gaia.tools.dispatcher.transcribe_audio",
            lambda p: f"Audio Transcription:\nSpoken words from {p}",
        )
        out = read_file.invoke({"file_path": str(audio_path)})
        assert "Spoken words" in out

    def test_unsupported_extension(self):
        out = read_file.invoke({"file_path": "/tmp/archive.unknownext"})
        assert out.startswith("[read_file] unsupported file type")


class TestMediaLazyInitAndRoster:
    def test_media_module_has_no_eager_client_init(self, monkeypatch):
        monkeypatch.setattr(media_mod, "_media_config", None)
        monkeypatch.setattr(media_mod, "_vlm_system_prompt", None)
        monkeypatch.setattr(media_mod, "_clients", {})

        mock_client_cls = MagicMock()
        monkeypatch.setattr(media_mod, "InferenceClient", mock_client_cls)
        assert media_mod._clients == {}
        assert mock_client_cls.call_count == 0

    def test_analyze_image_uses_lazy_client_and_default_vlm(self, tmp_path, monkeypatch):
        img = tmp_path / "pic.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\nfakepng")

        monkeypatch.setattr(media_mod, "_media_config", None)
        monkeypatch.setattr(media_mod, "_vlm_system_prompt", "Be precise.")
        monkeypatch.setattr(media_mod, "_clients", {})
        monkeypatch.setattr(media_mod, "load_config", lambda: {})
        monkeypatch.setattr(media_mod, "get_hf_token", lambda: "hf-test-token")

        fake_client = MagicMock()
        fake_client.chat_completion.return_value = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="A blue circle."))]
        )
        mock_client_cls = MagicMock(return_value=fake_client)
        monkeypatch.setattr(media_mod, "InferenceClient", mock_client_cls)

        res = media_mod.analyze_image.invoke({"image_path": str(img), "question": "What shape?"})
        assert res == "A blue circle."
        mock_client_cls.assert_called_once_with(provider="auto", api_key="hf-test-token")
        assert fake_client.chat_completion.call_args.kwargs["model"] == "Qwen/Qwen2.5-VL-72B-Instruct"

    def test_tool_roster_exports_exact_12_tools(self):
        tools = tools_pkg.get_tools()
        assert len(tools) == 12
        assert len(tools_pkg.ALL_TOOLS) == 12
        names = {t.name for t in tools}
        assert names == {
            "tavily_web_search",
            "duck_web_search",
            "wiki_search",
            "wikipedia_page_fetch",
            "wikipedia_page_as_of",
            "arxiv_search",
            "fetch_webpage",
            "youtube_transcript",
            "read_file",
            "analyze_image",
            "python_eval",
            "search_session_docs",
        }
