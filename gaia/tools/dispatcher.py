"""Unified file-reading tool that dispatches by extension and integrates session RAG."""
from pathlib import Path
from typing import Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import InjectedToolArg, tool

from gaia.session_rag import maybe_ingest_document
from gaia.tools.files import (
    extract_zip,
    read_csv,
    read_docx,
    read_excel,
    read_pdf,
    read_pptx,
    read_text_file,
)
from gaia.tools.media import transcribe_audio

_TABULAR_MAX_CHARS = 16000

_TEXT_EXTENSIONS = frozenset({
    ".txt",
    ".md",
    ".py",
    ".json",
    ".jsonld",
    ".yaml",
    ".yml",
    ".xml",
    ".html",
    ".log",
})

_AUDIO_EXTENSIONS = frozenset({
    ".mp3",
    ".wav",
    ".flac",
    ".ogg",
    ".m4a",
})

_IMAGE_EXTENSIONS = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".bmp",
})


_READER_ERROR_OR_EMPTY_PREFIXES = (
    "[read_pdf]",
    "[read_docx]",
    "[read_pptx]",
    "[read_text_file]",
    "[transcribe_audio]",
    "[Empty PDF]",
    "[Empty document]",
    "[Empty presentation]",
)


def _cap_direct_output(text: str, max_chars: int = _TABULAR_MAX_CHARS) -> str:
    """Cap direct tabular or archive outputs cleanly when unusually large."""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n... [truncated {omitted} chars]"


@tool
def read_file(
    file_path: str,
    sheet_name: str | None = None,
    config: Annotated[RunnableConfig, InjectedToolArg] = None,
) -> str:
    """Read a local file by routing automatically based on its extension.

    Supported formats:
    - Documents: .pdf, .docx, .pptx
    - Text & code: .txt, .md, .py, .json, .jsonld, .yaml, .yml, .xml, .html, .log
    - Spreadsheets & tables: .csv, .xlsx, .xls (pass sheet_name for Excel sheets)
    - Archives: .zip (safely extracts and lists contents)
    - Audio: .mp3, .wav, .flac, .ogg, .m4a (transcribes to text)
    - Images: .png, .jpg, .jpeg, .webp, .gif, .bmp (directs to analyze_image)

    Args:
        file_path: Path to the local file to read.
        sheet_name: Optional worksheet name when reading .xlsx/.xls files.

    Returns:
        The file's content, a structured table view, or a Document Receipt if
        the document was indexed into session storage for targeted search.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext in _IMAGE_EXTENSIONS:
        return (
            f"'{file_path}' is an image file ({ext}). "
            f"Call analyze_image(image_path='{file_path}', question='<your specific question>') "
            "to inspect its visual content."
        )

    if ext == ".csv":
        return _cap_direct_output(read_csv(file_path))

    if ext in (".xlsx", ".xls"):
        return _cap_direct_output(read_excel(file_path, sheet_name=sheet_name))

    if ext == ".zip":
        return _cap_direct_output(extract_zip(file_path))

    if ext == ".pdf":
        result = read_pdf(file_path)
    elif ext == ".docx":
        result = read_docx(file_path)
    elif ext == ".pptx":
        result = read_pptx(file_path)
    elif ext in _TEXT_EXTENSIONS:
        result = read_text_file(file_path)
    elif ext in _AUDIO_EXTENSIONS:
        result = transcribe_audio(file_path)
    else:
        return f"[read_file] unsupported file type: '{ext}' for {file_path}"

    if result.startswith(_READER_ERROR_OR_EMPTY_PREFIXES):
        return result

    return maybe_ingest_document(
        result,
        source=file_path,
        config=config,
        title=path.name,
    )
