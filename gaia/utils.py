import os
import re
import shutil
import time
from pathlib import Path

import requests
import yaml
from langchain_core.messages import SystemMessage


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"

_YOUTUBE_ID_RE = re.compile(
    r'(?:youtube\.com/watch\?v=|youtu\.be/|youtube\.com/embed/|youtube\.com/v/|youtube\.com/shorts/)([\w-]{11})'
)


def extract_youtube_id(url: str) -> str | None:
    """Pull the 11-char video ID from any common YouTube URL form, or accept a bare ID."""
    m = _YOUTUBE_ID_RE.search(url)
    if m:
        return m.group(1)
    if re.fullmatch(r'[\w-]{11}', url.strip()):
        return url.strip()
    return None


_FINAL_ANSWER_RE = re.compile(
    r'FINAL ANSWER\s*\*{0,2}:\*{0,2}\s*(.*)',
    re.DOTALL | re.IGNORECASE,
)


def _strip_answer_wrappers(value: str) -> str:
    """Strip balanced surrounding markdown bold, code ticks, or quotes."""
    value = value.strip()
    while True:
        prev = value
        for left, right in (("**", "**"), ("__", "__"), ("`", "`"), ('"', '"'), ("'", "'")):
            if len(value) >= len(left) + len(right) and value.startswith(left) and value.endswith(right):
                inner = value[len(left):len(value) - len(right)].strip()
                # Preserve comma-separated quoted items like '"a", "b"'
                if left in ('"', "'") and left in inner:
                    continue
                value = inner
        if value == prev:
            break
    return value


def extract_final_answer(text: str | None) -> str:
    """Extract the value after 'FINAL ANSWER:' (case-insensitive).

    Returns an empty string when no 'FINAL ANSWER:' marker is present so
    intermediate reasoning is never mistaken for a final answer.
    """
    content = text or ""
    m = _FINAL_ANSWER_RE.search(content)
    if not m:
        return ""
    return _strip_answer_wrappers(m.group(1))


def get_hf_token() -> str | None:
    """Return the Hugging Face API token from HF_INFERENCE_KEY or HF_TOKEN."""
    token = os.getenv("HF_INFERENCE_KEY") or os.getenv("HF_TOKEN")
    return token or None


def load_config(config_path: str | Path | None = None) -> dict:
    """Load YAML configuration, defaulting to config.yaml at the repository root."""
    path = Path(config_path) if config_path is not None else _DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _find_local_file(local_files_dir: Path, task_id: str, file_name: str, safe_name: str) -> Path | None:
    """Locate a matching attachment inside an offline local files directory."""
    root = local_files_dir.resolve()
    candidates = [
        root / task_id / safe_name,
        root / safe_name,
    ]
    raw_rel = Path(file_name)
    if not raw_rel.is_absolute():
        candidate = (root / raw_rel).resolve()
        try:
            candidate.relative_to(root)
            candidates.append(candidate)
        except ValueError:
            pass

    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def download_task_file(
    task_id: str,
    file_name: str,
    base_url: str,
    files_dir: str,
    max_retries: int = 3,
    timeout: int = 30,
    local_files_dir: str | Path | None = None,
) -> tuple[str | None, str]:
    """Download a task file from the GAIA scoring API (or stage it from local_files_dir).

    Returns (local_path, error_message). On success the error string is empty;
    on failure local_path is None and the error string says what went wrong.
    When ``local_files_dir`` is provided and contains a matching non-empty file,
    it is copied into ``files_dir`` without making any HTTP requests.
    Retries on 5xx and network errors with exponential backoff (2s, 4s); 4xx
    is treated as a definitive "no file" answer and not retried.
    """
    if not task_id or not file_name:
        return None, "missing task_id or file_name"

    safe_name = Path(file_name).name
    if not safe_name:
        return None, f"invalid file_name '{file_name}'"

    try:
        save_dir = Path(files_dir) / task_id
        save_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        return None, f"could not create cache dir: {e}"

    local_path = save_dir / safe_name
    if local_path.exists() and local_path.stat().st_size > 0:
        return str(local_path), ""

    if local_files_dir is not None:
        source_path = _find_local_file(Path(local_files_dir), task_id, file_name, safe_name)
        if source_path is not None:
            try:
                if source_path.resolve() != local_path.resolve():
                    shutil.copy2(source_path, local_path)
                return str(local_path), ""
            except Exception as e:
                return None, f"could not copy local file: {e}"

    url = f"{base_url}/files/{task_id}"
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, timeout=timeout)
            status = response.status_code
            if status >= 500:
                last_err = f"HTTP {status} (attempt {attempt}/{max_retries})"
                if attempt < max_retries:
                    time.sleep(2 * attempt)
                continue
            if status >= 400:
                return None, f"HTTP {status} from {url}"
            if not response.content:
                last_err = f"empty body (attempt {attempt}/{max_retries})"
                if attempt < max_retries:
                    time.sleep(2 * attempt)
                continue
            local_path.write_bytes(response.content)
            return str(local_path), ""
        except requests.RequestException as e:
            last_err = f"{type(e).__name__}: {e} (attempt {attempt}/{max_retries})"
            if attempt < max_retries:
                time.sleep(2 * attempt)
        except Exception as e:
            return None, f"unexpected error: {type(e).__name__}: {e}"

    return None, f"all {max_retries} attempts failed; last: {last_err}"


def load_prompt(prompt_location: str | Path) -> SystemMessage:
    """Load system prompt from YAML file."""
    with open(prompt_location, "r", encoding="utf-8") as f:
        try:
            prompt = yaml.safe_load(f)["prompt"]
            return SystemMessage(content=prompt)
        except yaml.YAMLError as exc:
            print(exc)
            return SystemMessage(content="You are a helpful assistant.")
