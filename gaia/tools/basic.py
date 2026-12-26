"""Sandboxed Python code execution tool supporting E2B and hardened local execution."""
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from langchain_core.tools import tool

from gaia.utils import load_config

logger = logging.getLogger(__name__)

_DEFAULT_SANDBOX_CONFIG = {
    "backend": "e2b",
    "fallback_to_local": True,
    "timeout_seconds": 30,
    "max_output_chars": 8000,
}


def _get_sandbox_config() -> dict:
    """Lazily read sandbox settings from config.yaml with safe defaults."""
    cfg = dict(_DEFAULT_SANDBOX_CONFIG)
    try:
        loaded = load_config() or {}
        sandbox_cfg = loaded.get("sandbox")
        if isinstance(sandbox_cfg, dict):
            cfg.update(sandbox_cfg)
    except Exception as exc:
        logger.warning("Could not load sandbox config, using defaults: %s", exc)
    return cfg


def _cap_output(text: str, max_chars: int) -> str:
    """Truncate output cleanly to at most max_chars characters."""
    if max_chars > 0 and len(text) > max_chars:
        omitted = len(text) - max_chars
        return f"{text[:max_chars]}\n... [output truncated, {omitted} chars omitted]"
    return text


def _run_local_python(code: str, timeout_seconds: int, max_output_chars: int) -> str:
    """Execute Python code in an isolated local subprocess with guaranteed cleanup."""
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", encoding="utf-8", delete=False
        ) as tmp_file:
            tmp_file.write(code)
            tmp_path = tmp_file.name

        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if result.returncode == 0:
            body = result.stdout
            if result.stderr:
                body = f"{body}\nStderr:\n{result.stderr}" if body else f"Stderr:\n{result.stderr}"
            return _cap_output(f"Output:\n{body}", max_output_chars)

        parts = []
        if result.stdout:
            parts.append(result.stdout)
        if result.stderr:
            parts.append(result.stderr)
        combined = "\n".join(parts)
        return _cap_output(
            f"[python_eval] exit {result.returncode}:\n{combined}",
            max_output_chars,
        )
    except subprocess.TimeoutExpired:
        return f"[python_eval] execution timed out ({timeout_seconds}s limit)"
    except Exception as exc:
        return f"[python_eval] failed: {exc}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _upload_files_to_sandbox(sandbox, file_paths: list[str] | None) -> None:
    """Upload existing local files to both basename and original path inside the sandbox."""
    if not file_paths:
        return

    uploaded: set[str] = set()
    for raw_path in file_paths:
        if not raw_path:
            continue
        local_path = Path(raw_path)
        if not local_path.is_file():
            continue
        data = local_path.read_bytes()
        targets = {local_path.name, str(raw_path)}
        if str(raw_path).startswith("./"):
            targets.add(str(raw_path)[2:])
        for target in sorted(targets):
            if target and target not in uploaded:
                sandbox.files.write(target, data)
                uploaded.add(target)


def _run_e2b_python(
    code: str,
    file_paths: list[str] | None,
    api_key: str,
    timeout_seconds: int,
    max_output_chars: int,
) -> str:
    """Execute Python code inside an ephemeral E2B code-interpreter sandbox."""
    from e2b_code_interpreter import Sandbox

    sandbox = None
    try:
        if callable(getattr(Sandbox, "create", None)):
            sandbox = Sandbox.create(api_key=api_key, timeout=timeout_seconds)
        else:
            sandbox = Sandbox(api_key=api_key, timeout=timeout_seconds)

        _upload_files_to_sandbox(sandbox, file_paths)
        execution = sandbox.run_code(code, timeout=timeout_seconds)

        logs = getattr(execution, "logs", None)
        stdout_lines = list(getattr(logs, "stdout", None) or [])
        stderr_lines = list(getattr(logs, "stderr", None) or [])

        result_texts = []
        for res in getattr(execution, "results", None) or []:
            text = getattr(res, "text", None)
            if text is None:
                text = str(res)
            if text:
                result_texts.append(str(text))

        stdout_text = "".join(stdout_lines)
        stderr_text = "".join(stderr_lines)
        err = getattr(execution, "error", None)

        if err is not None:
            err_name = getattr(err, "name", "Error")
            err_value = getattr(err, "value", "")
            err_tb = getattr(err, "traceback", "")
            detail_parts = []
            if stdout_text:
                detail_parts.append(f"Stdout:\n{stdout_text}")
            if stderr_text:
                detail_parts.append(f"Stderr:\n{stderr_text}")
            detail_parts.append(f"{err_name}: {err_value}".strip())
            if err_tb:
                detail_parts.append(str(err_tb))
            return _cap_output(
                "[python_eval] error:\n" + "\n".join(detail_parts),
                max_output_chars,
            )

        output_parts = []
        if stdout_text:
            output_parts.append(stdout_text.rstrip("\n"))
        if result_texts:
            output_parts.append("\n".join(result_texts))
        if stderr_text:
            output_parts.append(f"Stderr:\n{stderr_text.rstrip()}")

        combined = "\n".join(output_parts)
        return _cap_output(f"Output:\n{combined}", max_output_chars)
    except Exception as exc:
        return _cap_output(f"[python_eval] E2B execution failed: {exc}", max_output_chars)
    finally:
        if sandbox is not None:
            try:
                if hasattr(sandbox, "kill"):
                    sandbox.kill()
                elif hasattr(sandbox, "close"):
                    sandbox.close()
            except Exception:
                pass


@tool
def python_eval(code: str, file_paths: list[str] | None = None) -> str:
    """Execute a Python snippet and return its stdout, results, or error output.

    Use this for arithmetic, logic, data processing, or analyzing local files
    (such as CSVs, Excel workbooks, or downloaded scripts).

    Args:
        code: Python source code to execute.
        file_paths: Optional list of local file paths to make available inside
            the sandbox (accessible by both their basename and provided path).

    Returns:
        Execution output prefixed with ``Output:`` on success, or an error
        message prefixed with ``[python_eval]``.
    """
    cfg = _get_sandbox_config()
    backend = str(cfg.get("backend", "e2b")).lower()
    fallback_to_local = bool(cfg.get("fallback_to_local", True))
    timeout_seconds = int(cfg.get("timeout_seconds", 30))
    max_output_chars = int(cfg.get("max_output_chars", 8000))

    if backend == "local":
        return _run_local_python(code, timeout_seconds, max_output_chars)

    if backend != "e2b":
        return f"[python_eval] unsupported sandbox backend: '{backend}'"

    api_key = os.getenv("E2B_API_KEY")
    if not api_key:
        if fallback_to_local:
            logger.warning(
                "E2B_API_KEY not set; falling back to local Python subprocess execution."
            )
            return _run_local_python(code, timeout_seconds, max_output_chars)
        return (
            "[python_eval] E2B_API_KEY is not set and fallback_to_local is disabled. "
            "Set E2B_API_KEY in your environment to run code in the E2B sandbox."
        )

    try:
        return _run_e2b_python(
            code=code,
            file_paths=file_paths,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            max_output_chars=max_output_chars,
        )
    except ImportError:
        if fallback_to_local:
            logger.warning(
                "e2b-code-interpreter is not installed; falling back to local Python subprocess."
            )
            return _run_local_python(code, timeout_seconds, max_output_chars)
        return (
            "[python_eval] e2b-code-interpreter is not installed and fallback_to_local is disabled. "
            "Install 'e2b-code-interpreter' or enable fallback_to_local in config.yaml."
        )
