"""
document_loader.py
==================

RAG PIPELINE STEP 1 + 2:  PDF  ->  raw text  ->  overlapping text chunks.

This module is deliberately "low level": we open the PDF ourselves with
PyMuPDF, read it page by page, and write our own chunking function so the
mechanics of RAG stay visible instead of being hidden inside a framework.

Nothing here knows anything about embeddings, Qdrant or the LLM. It only
produces a list of plain dictionaries that look like this:

    {
        "text":        "the actual chunk of text ...",
        "filename":    "handbook.pdf",
        "page":        7,
        "chunk_index": 2,
    }

Keeping `filename` and `page` next to the text is what later lets the UI
say "this answer came from handbook.pdf, page 7".
"""

from __future__ import annotations

import re
from typing import Any

# PyMuPDF's modern import name is `pymupdf`; older releases only ship the
# legacy `fitz` alias, which now emits a deprecation warning. Try the new
# name first so the project is quiet on new versions and still runs on old ones.
try:
    import pymupdf
except ImportError:  # PyMuPDF < 1.24.3
    import fitz as pymupdf

# ---------------------------------------------------------------------------
# Chunking configuration
#
# We measure chunks in *words* rather than characters because words are a
# rough stand-in for tokens, and all-MiniLM-L6-v2 can only embed 256 tokens
# at a time (anything longer is silently truncated by the model).
#
# ~180 words is comfortably inside that limit, and a 40-word overlap means a
# sentence that happens to sit on a chunk boundary still appears whole in one
# of the two neighbouring chunks.
# ---------------------------------------------------------------------------
CHUNK_SIZE_WORDS = 180
CHUNK_OVERLAP_WORDS = 40

# A chunk shorter than this is almost always a page number, a header or a
# stray footnote. Indexing those just adds noise to the search results.
MIN_CHUNK_WORDS = 10


class PDFLoadError(Exception):
    """Raised when a file cannot be read as a usable PDF."""


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Tidy up the raw text that comes out of a PDF.

    PDF extraction produces a lot of hard line breaks (one per visual line on
    the page), plus hyphens where a word was split across two lines. Left
    alone, that noise ends up inside the embeddings and inside the prompt we
    send to the LLM, so we normalise it once, here.
    """
    # "inter-\nnational" -> "international"
    text = re.sub(r"-\n(?=\w)", "", text)

    # Collapse every run of whitespace (newlines, tabs, double spaces)
    # into a single space.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ---------------------------------------------------------------------------
# STEP 1: PDF -> text, page by page
# ---------------------------------------------------------------------------
def extract_pages(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """
    Extract the text of every page of one PDF.

    We read from `file_bytes` (not from a path) because Streamlit hands us an
    in-memory upload, and we never need to save the file to disk.

    Returns a list of `{"page": 1-based page number, "text": cleaned text}`.
    Pages that contain no extractable text (e.g. a scanned image) are skipped
    rather than stored as empty strings.

    Raises:
        PDFLoadError: the bytes are not a PDF, the file is corrupt, or the
            PDF is password protected.
    """
    try:
        # `filetype="pdf"` makes PyMuPDF fail loudly on a mislabelled file
        # (say, a .docx renamed to .pdf) instead of guessing.
        document = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several different error types
        raise PDFLoadError(f"'{filename}' could not be opened as a PDF: {exc}") from exc

    with document:
        if document.needs_pass:
            raise PDFLoadError(
                f"'{filename}' is password protected, so its text cannot be read."
            )

        pages: list[dict[str, Any]] = []
        for page_number, page in enumerate(document, start=1):
            # "text" mode returns the plain reading-order text of the page.
            raw = page.get_text("text")
            cleaned = clean_text(raw)

            if cleaned:
                pages.append({"page": page_number, "text": cleaned})

    return pages


# ---------------------------------------------------------------------------
# STEP 2: text -> overlapping chunks
# ---------------------------------------------------------------------------
def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """
    Split one long string into overlapping word windows.

    This is the classic RAG "sliding window" chunker:

        words:  [0 .......... 180][140 .......... 320][280 .......... 460]
                        |__ 40-word overlap __|

    Why chunk at all? Two reasons:
      1. The embedding model can only read 256 tokens at a time, so a whole
         page would be truncated.
      2. Retrieval is more precise on small chunks -- we want to hand the LLM
         the one paragraph that answers the question, not forty pages.

    Why overlap? So a fact that straddles a boundary is not cut in half in
    every single chunk.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    # `step` is how far the window slides each time.
    step = chunk_size - overlap
    chunks: list[str] = []

    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]

        # Keep a very short trailing window only if it is the first chunk
        # (i.e. the whole page is short); otherwise its content is already
        # covered by the previous chunk's overlap.
        if len(window) < MIN_CHUNK_WORDS and chunks:
            break

        chunks.append(" ".join(window))

        # We have reached the end of the text.
        if start + chunk_size >= len(words):
            break

    return chunks


def load_and_chunk_pdf(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """
    Run steps 1 and 2 for a single PDF: bytes -> page texts -> chunk records.

    Each returned record carries its own metadata, which is what makes the
    final answer citable.
    """
    pages = extract_pages(file_bytes, filename)

    if not pages:
        raise PDFLoadError(
            f"No text could be extracted from '{filename}'. "
            "It may be an empty PDF or a scan of images (which would need OCR)."
        )

    records: list[dict[str, Any]] = []

    # Chunk each page separately. Doing it per page (instead of concatenating
    # the whole document first) means every chunk belongs to exactly one page,
    # so the page number we store is always correct.
    for page in pages:
        for chunk_index, chunk in enumerate(chunk_text(page["text"])):
            records.append(
                {
                    "text": chunk,
                    "filename": filename,
                    "page": page["page"],
                    "chunk_index": chunk_index,
                }
            )

    return records


def load_and_chunk_many(
    files: list[tuple[str, bytes]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Chunk several PDFs, tolerating individual failures.

    Args:
        files: list of `(filename, file_bytes)` pairs.

    Returns:
        `(records, errors)` -- every chunk we managed to build, plus a
        human-readable error message for each file that failed. One broken
        upload should never stop the other uploads from being indexed.
    """
    records: list[dict[str, Any]] = []
    errors: list[str] = []

    for filename, file_bytes in files:
        try:
            records.extend(load_and_chunk_pdf(file_bytes, filename))
        except PDFLoadError as exc:
            errors.append(str(exc))
        except Exception as exc:  # unexpected, but keep processing the rest
            errors.append(f"Unexpected problem while reading '{filename}': {exc}")

    return records, errors
