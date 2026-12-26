"""Plain helper functions for reading documents, spreadsheets, and archives."""
import os
import zipfile
from pathlib import Path

_CSV_MAX_DISPLAY_ROWS = 50
_EXCEL_MAX_DISPLAY_ROWS = 200


def read_pdf(file_path: str) -> str:
    """Extract text content from a PDF file with page separators."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(file_path)
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text()
            if page_text and page_text.strip():
                pages.append(f"--- Page {idx} ---\n{page_text}")
        return "\n\n".join(pages) if pages else "[Empty PDF]"
    except Exception as exc:
        return f"[read_pdf] failed to read PDF: {exc}"


def read_docx(file_path: str) -> str:
    """Extract paragraphs and tables from a Word document (.docx)."""
    from docx import Document

    try:
        doc = Document(file_path)
        parts = []

        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        if paragraphs:
            parts.append("\n".join(paragraphs))

        for idx, table in enumerate(doc.tables, start=1):
            rows = [
                " | ".join(cell.text.strip() for cell in row.cells)
                for row in table.rows
            ]
            rows = [r for r in rows if r.strip()]
            if rows:
                parts.append(f"--- Table {idx} ---\n" + "\n".join(rows))

        return "\n\n".join(parts) if parts else "[Empty document]"
    except Exception as exc:
        return f"[read_docx] failed to read DOCX: {exc}"


def _extract_pptx_shapes(shapes, out: list[str]) -> None:
    """Recursively extract text frames and tables from PowerPoint shapes."""
    for shape in shapes:
        if getattr(shape, "has_table", False):
            rows = [
                " | ".join(cell.text.strip() for cell in row.cells)
                for row in shape.table.rows
            ]
            rows = [r for r in rows if r.strip()]
            if rows:
                out.append("[Table]\n" + "\n".join(rows))
        elif hasattr(shape, "shapes"):
            _extract_pptx_shapes(shape.shapes, out)
        elif getattr(shape, "has_text_frame", False):
            text = shape.text_frame.text.strip()
            if text:
                out.append(text)
        elif hasattr(shape, "text") and shape.text and shape.text.strip():
            out.append(shape.text.strip())


def read_pptx(file_path: str) -> str:
    """Extract slide text, tables, and speaker notes from a PowerPoint file (.pptx)."""
    from pptx import Presentation

    try:
        prs = Presentation(file_path)
        slides_out = []

        for slide_num, slide in enumerate(prs.slides, start=1):
            slide_parts = [f"--- Slide {slide_num} ---"]
            _extract_pptx_shapes(slide.shapes, slide_parts)

            if getattr(slide, "has_notes_slide", False):
                notes_frame = getattr(slide.notes_slide, "notes_text_frame", None)
                notes_text = notes_frame.text.strip() if notes_frame and notes_frame.text else ""
                if notes_text:
                    slide_parts.append(f"[Speaker Notes]\n{notes_text}")

            if len(slide_parts) > 1:
                slides_out.append("\n".join(slide_parts))

        return "\n\n".join(slides_out) if slides_out else "[Empty presentation]"
    except Exception as exc:
        return f"[read_pptx] failed to read PPTX: {exc}"


def read_text_file(file_path: str) -> str:
    """Read a UTF-8 plain text, code, markup, or structured text file."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except Exception as exc:
        return f"[read_text_file] failed: {exc}"


def read_csv(file_path: str) -> str:
    """Read and summarize a CSV file using Polars without duplicating rows."""
    import polars as pl

    try:
        df = pl.read_csv(file_path)
        schema_str = ", ".join(f"{col}: {dtype}" for col, dtype in df.schema.items())

        with pl.Config(
            tbl_rows=_CSV_MAX_DISPLAY_ROWS,
            tbl_cols=-1,
            tbl_width_chars=1000,
            fmt_str_lengths=200,
        ):
            parts = [
                f"CSV File — {len(df)} rows, {len(df.columns)} columns",
                f"Schema: {schema_str}",
                f"Column Statistics:\n{df.describe()}",
            ]
            if len(df) <= _CSV_MAX_DISPLAY_ROWS:
                parts.append(f"Data (all {len(df)} rows):\n{df}")
            else:
                parts.append(
                    f"Data (first {_CSV_MAX_DISPLAY_ROWS} of {len(df)} rows):\n"
                    f"{df.head(_CSV_MAX_DISPLAY_ROWS)}\n"
                    f"Use python_eval with file_paths=['{file_path}'] to inspect all {len(df)} rows."
                )

        return "\n\n".join(parts)
    except Exception as exc:
        return f"[read_csv] failed to read CSV: {exc}"


def _read_excel_sheet_openpyxl_fallback(file_path: str, sheet_name: str, sheet_names: list[str]) -> str:
    """Fallback Excel reader using openpyxl directly for sheets Polars cannot parse."""
    import openpyxl

    wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    try:
        ws = wb[sheet_name]
        rows = []
        total_rows = 0
        for row in ws.iter_rows(values_only=True):
            if any(cell is not None for cell in row):
                total_rows += 1
                if len(rows) < _EXCEL_MAX_DISPLAY_ROWS:
                    rows.append(" | ".join("" if c is None else str(c) for c in row))
    finally:
        wb.close()

    header = (
        f"Excel File — Available sheets: {sheet_names}\n"
        f"Sheet '{sheet_name}' — {total_rows} non-empty rows"
    )
    if not rows:
        return f"{header}\n\n[Empty sheet]"
    body = "\n".join(rows)
    if total_rows > _EXCEL_MAX_DISPLAY_ROWS:
        body += (
            f"\n... ({total_rows - _EXCEL_MAX_DISPLAY_ROWS} more rows omitted; "
            f"use python_eval with file_paths=['{file_path}'] for full analysis)"
        )
    return f"{header}\n\n{body}"


def read_excel(file_path: str, sheet_name: str | None = None) -> str:
    """Read an Excel workbook (.xlsx/.xls) listing sheets and returning schema + data."""
    import openpyxl
    import polars as pl

    try:
        wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
        try:
            sheet_names = list(wb.sheetnames)
        finally:
            wb.close()
    except Exception as exc:
        return f"[read_excel] failed to open workbook: {exc}"

    if not sheet_names:
        return "[read_excel] workbook contains no sheets"

    selected_sheet = sheet_names[0] if sheet_name is None else sheet_name
    if selected_sheet not in sheet_names:
        return (
            f"[read_excel] sheet '{selected_sheet}' not found. "
            f"Available sheets: {sheet_names}"
        )

    try:
        df = pl.read_excel(
            file_path,
            sheet_name=selected_sheet,
            engine="openpyxl",
            raise_if_empty=False,
        )
    except Exception:
        try:
            return _read_excel_sheet_openpyxl_fallback(file_path, selected_sheet, sheet_names)
        except Exception as exc:
            return f"[read_excel] failed to read sheet '{selected_sheet}': {exc}"

    schema_str = ", ".join(f"{col}: {dtype}" for col, dtype in df.schema.items())
    with pl.Config(
        tbl_rows=_EXCEL_MAX_DISPLAY_ROWS,
        tbl_cols=-1,
        tbl_width_chars=1000,
        fmt_str_lengths=200,
    ):
        parts = [
            f"Excel File — Available sheets: {sheet_names}",
            f"Sheet '{selected_sheet}' — {len(df)} rows, {len(df.columns)} columns",
            f"Schema: {schema_str}",
        ]
        if len(df) == 0:
            parts.append("[Empty sheet]")
        elif len(df) <= _EXCEL_MAX_DISPLAY_ROWS:
            parts.append(f"Data (all {len(df)} rows):\n{df}")
        else:
            parts.append(
                f"Data (first {_EXCEL_MAX_DISPLAY_ROWS} of {len(df)} rows):\n"
                f"{df.head(_EXCEL_MAX_DISPLAY_ROWS)}\n"
                f"Use python_eval with file_paths=['{file_path}'] to inspect all {len(df)} rows."
            )

    return "\n\n".join(parts)


def extract_zip(file_path: str) -> str:
    """Safely extract a ZIP archive with path-traversal protection and list its files."""
    try:
        extract_dir = (Path(file_path).parent / Path(file_path).stem).resolve()
        extract_dir_str = str(extract_dir)

        with zipfile.ZipFile(file_path, "r") as zip_ref:
            for member in zip_ref.infolist():
                member_path = (extract_dir / member.filename).resolve()
                if os.path.commonpath([extract_dir_str, str(member_path)]) != extract_dir_str:
                    return (
                        f"[extract_zip] unsafe archive member rejected: '{member.filename}' "
                        "(path escapes extraction directory)"
                    )

            extract_dir.mkdir(parents=True, exist_ok=True)
            zip_ref.extractall(extract_dir)

        results = [f"ZIP Archive extracted to: {extract_dir}\n\nContents:"]
        for root, _, files in os.walk(extract_dir):
            for fname in sorted(files):
                full_path = os.path.join(root, fname)
                rel_path = os.path.relpath(full_path, extract_dir)
                file_size = os.path.getsize(full_path)
                results.append(f"  - {rel_path} ({file_size} bytes)")

        results.append(
            f"\nUse read_file on the extracted files inside: {extract_dir}/"
        )
        return "\n".join(results)
    except Exception as exc:
        return f"[extract_zip] failed: {exc}"
