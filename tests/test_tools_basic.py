"""Tests for sandboxed python_eval in gaia/tools/basic.py."""
import os
import sys
import tempfile
import types
from unittest.mock import MagicMock

import pytest

import gaia.tools.basic as basic_mod
from gaia.tools.basic import python_eval


def test_calculator_is_removed():
    assert not hasattr(basic_mod, "calculator")


class TestPythonEvalLocal:
    def _force_local(self, monkeypatch, timeout_seconds=30, max_output_chars=8000):
        monkeypatch.setattr(
            basic_mod,
            "load_config",
            lambda: {
                "sandbox": {
                    "backend": "local",
                    "fallback_to_local": True,
                    "timeout_seconds": timeout_seconds,
                    "max_output_chars": max_output_chars,
                }
            },
        )

    def test_success_returns_stdout(self, monkeypatch):
        self._force_local(monkeypatch)
        out = python_eval.invoke({"code": "print('hello world')"})
        assert out.startswith("Output:\n")
        assert "hello world" in out

    def test_uses_current_python_executable(self, monkeypatch):
        self._force_local(monkeypatch)
        out = python_eval.invoke({"code": "import sys; print(sys.executable)"})
        assert sys.executable in out

    def test_runtime_error_returns_error_prefix(self, monkeypatch):
        self._force_local(monkeypatch)
        out = python_eval.invoke({"code": "1 / 0"})
        assert out.startswith("[python_eval] exit")
        assert "ZeroDivisionError" in out

    def test_syntax_error_returns_error_prefix(self, monkeypatch):
        self._force_local(monkeypatch)
        out = python_eval.invoke({"code": "def (broken"})
        assert out.startswith("[python_eval] exit")

    def test_computes_value(self, monkeypatch):
        self._force_local(monkeypatch)
        out = python_eval.invoke({"code": "print(2 ** 10)"})
        assert "1024" in out

    def test_caps_long_output(self, monkeypatch):
        self._force_local(monkeypatch, max_output_chars=120)
        out = python_eval.invoke({"code": "print('x' * 500)"})
        assert "output truncated" in out
        assert len(out) < 220

    def test_timeout_deletes_temp_file(self, monkeypatch):
        self._force_local(monkeypatch, timeout_seconds=1)
        created_paths = []
        real_named_tmp = tempfile.NamedTemporaryFile

        def tracking_tmp(*args, **kwargs):
            handle = real_named_tmp(*args, **kwargs)
            created_paths.append(handle.name)
            return handle

        monkeypatch.setattr(basic_mod.tempfile, "NamedTemporaryFile", tracking_tmp)
        out = python_eval.invoke({"code": "import time; time.sleep(5)"})
        assert "timed out (1s limit)" in out
        assert len(created_paths) == 1
        assert not os.path.exists(created_paths[0])


class TestPythonEvalE2B:
    def _configure_e2b(
        self,
        monkeypatch,
        fallback_to_local=True,
        timeout_seconds=30,
        max_output_chars=8000,
    ):
        monkeypatch.setattr(
            basic_mod,
            "load_config",
            lambda: {
                "sandbox": {
                    "backend": "e2b",
                    "fallback_to_local": fallback_to_local,
                    "timeout_seconds": timeout_seconds,
                    "max_output_chars": max_output_chars,
                }
            },
        )

    def test_missing_api_key_falls_back_to_local(self, monkeypatch):
        self._configure_e2b(monkeypatch, fallback_to_local=True)
        monkeypatch.delenv("E2B_API_KEY", raising=False)
        out = python_eval.invoke({"code": "print(6 * 7)"})
        assert out.startswith("Output:\n")
        assert "42" in out

    def test_missing_api_key_without_fallback_returns_error(self, monkeypatch):
        self._configure_e2b(monkeypatch, fallback_to_local=False)
        monkeypatch.delenv("E2B_API_KEY", raising=False)
        out = python_eval.invoke({"code": "print(1)"})
        assert out.startswith("[python_eval]")
        assert "E2B_API_KEY" in out

    def test_e2b_execution_uploads_files_and_closes_sandbox(self, monkeypatch, tmp_path):
        self._configure_e2b(monkeypatch, fallback_to_local=False, timeout_seconds=15)
        monkeypatch.setenv("E2B_API_KEY", "test-e2b-key")

        data_file = tmp_path / "sample.csv"
        data_file.write_text("a,b\n1,2\n", encoding="utf-8")

        fake_sandbox = MagicMock()
        fake_execution = types.SimpleNamespace(
            logs=types.SimpleNamespace(stdout=["sum=3\n"], stderr=[]),
            results=[types.SimpleNamespace(text="3")],
            error=None,
        )
        fake_sandbox.run_code.return_value = fake_execution

        fake_sandbox_cls = MagicMock()
        fake_sandbox_cls.create.return_value = fake_sandbox

        fake_module = types.ModuleType("e2b_code_interpreter")
        fake_module.Sandbox = fake_sandbox_cls
        monkeypatch.setitem(sys.modules, "e2b_code_interpreter", fake_module)

        out = python_eval.invoke({
            "code": "print('sum=3')",
            "file_paths": [str(data_file)],
        })

        assert out.startswith("Output:\n")
        assert "sum=3" in out
        assert "3" in out
        fake_sandbox_cls.create.assert_called_once_with(
            api_key="test-e2b-key", timeout=15
        )
        written_targets = {
            call.args[0] for call in fake_sandbox.files.write.call_args_list
        }
        assert "sample.csv" in written_targets
        assert str(data_file) in written_targets
        fake_sandbox.run_code.assert_called_once_with("print('sum=3')", timeout=15)
        fake_sandbox.kill.assert_called_once()

    def test_e2b_execution_error_still_kills_sandbox(self, monkeypatch):
        self._configure_e2b(monkeypatch, fallback_to_local=False)
        monkeypatch.setenv("E2B_API_KEY", "test-e2b-key")

        fake_sandbox = MagicMock()
        fake_execution = types.SimpleNamespace(
            logs=types.SimpleNamespace(stdout=[], stderr=["oops\n"]),
            results=[],
            error=types.SimpleNamespace(
                name="ZeroDivisionError",
                value="division by zero",
                traceback="Traceback...",
            ),
        )
        fake_sandbox.run_code.return_value = fake_execution

        fake_sandbox_cls = MagicMock()
        fake_sandbox_cls.create.return_value = fake_sandbox

        fake_module = types.ModuleType("e2b_code_interpreter")
        fake_module.Sandbox = fake_sandbox_cls
        monkeypatch.setitem(sys.modules, "e2b_code_interpreter", fake_module)

        out = python_eval.invoke({"code": "1 / 0"})
        assert out.startswith("[python_eval] error:")
        assert "ZeroDivisionError" in out
        fake_sandbox.kill.assert_called_once()

    def test_missing_e2b_package_falls_back_when_enabled(self, monkeypatch):
        self._configure_e2b(monkeypatch, fallback_to_local=True)
        monkeypatch.setenv("E2B_API_KEY", "test-e2b-key")
        monkeypatch.setitem(sys.modules, "e2b_code_interpreter", None)

        out = python_eval.invoke({"code": "print('fallback-ok')"})
        assert out.startswith("Output:\n")
        assert "fallback-ok" in out
