"""Edge-case checks: chunking maths + error handling."""

import pymupdf

from document_loader import (
    CHUNK_OVERLAP_WORDS,
    CHUNK_SIZE_WORDS,
    PDFLoadError,
    chunk_text,
    load_and_chunk_many,
    load_and_chunk_pdf,
)

# --- chunking maths -------------------------------------------------------
print("chunk_text sanity")
text_500 = " ".join(f"w{i}" for i in range(500))
chunks = chunk_text(text_500)
print(f"  500 words -> {len(chunks)} chunks, lengths "
      f"{[len(c.split()) for c in chunks]}")
# Verify the overlap is real: last N words of chunk 0 == first N of chunk 1
tail = chunks[0].split()[-CHUNK_OVERLAP_WORDS:]
head = chunks[1].split()[:CHUNK_OVERLAP_WORDS]
assert tail == head, "overlap is not actually overlapping"
print(f"  overlap verified: {CHUNK_OVERLAP_WORDS} words shared, "
      f"e.g. {tail[0]}..{tail[-1]}")
# No word may be lost
assert chunks[0].split()[0] == "w0"
assert chunks[-1].split()[-1] == "w499"
print("  first and last words preserved")

print("  empty string ->", chunk_text(""))
print("  whitespace   ->", chunk_text("   \n  "))
print("  3 words      ->", chunk_text("only three words"))
assert chunk_text("") == []
assert chunk_text("only three words") == ["only three words"]
try:
    chunk_text("a b c", chunk_size=10, overlap=10)
    raise SystemExit("expected ValueError for overlap >= chunk_size")
except ValueError as exc:
    print("  overlap>=size raises:", exc)

# --- a long page must yield multiple chunks -------------------------------
print("\nmulti-chunk page")
doc = pymupdf.open()
page = doc.new_page()
long_text = ("The quick brown fox jumps over the lazy dog. " * 90).strip()
page.insert_textbox(pymupdf.Rect(40, 40, 560, 780), long_text, fontsize=8)
records = load_and_chunk_pdf(doc.tobytes(), "long.pdf")
doc.close()
print(f"  {len(records)} chunks, all page 1: "
      f"{all(r['page'] == 1 for r in records)}")
print(f"  chunk_index values: {[r['chunk_index'] for r in records]}")
assert len(records) > 1
assert [r["chunk_index"] for r in records] == list(range(len(records)))

# --- page numbers across many pages ---------------------------------------
print("\npage numbering across 5 pages")
doc = pymupdf.open()
for n in range(1, 6):
    p = doc.new_page()
    p.insert_textbox(
        pymupdf.Rect(56, 56, 540, 760),
        f"This is page number {n} of the document. " * 12,
        fontsize=11,
    )
records = load_and_chunk_pdf(doc.tobytes(), "five.pdf")
doc.close()
pages_seen = sorted({r["page"] for r in records})
print(f"  pages found: {pages_seen}")
assert pages_seen == [1, 2, 3, 4, 5]
# each chunk's text must mention its own page number -> metadata is correct
for r in records:
    assert f"page number {r['page']} " in r["text"], (r["page"], r["text"][:60])
print("  every chunk's page metadata matches its content")

# --- error handling --------------------------------------------------------
print("\nerror handling")

# not a PDF at all
try:
    load_and_chunk_pdf(b"this is definitely not a pdf", "fake.pdf")
    raise SystemExit("expected PDFLoadError for non-PDF bytes")
except PDFLoadError as exc:
    print("  non-PDF bytes ->", str(exc)[:80])

# a valid but completely empty PDF (one blank page, no text)
doc = pymupdf.open()
doc.new_page()
empty_bytes = doc.tobytes()
doc.close()
try:
    load_and_chunk_pdf(empty_bytes, "blank.pdf")
    raise SystemExit("expected PDFLoadError for text-free PDF")
except PDFLoadError as exc:
    print("  blank PDF ->", str(exc)[:80])

# zero-byte upload
try:
    load_and_chunk_pdf(b"", "zero.pdf")
    raise SystemExit("expected PDFLoadError for empty bytes")
except PDFLoadError as exc:
    print("  zero bytes ->", str(exc)[:80])

# one bad file must not stop a good one
doc = pymupdf.open()
p = doc.new_page()
p.insert_textbox(pymupdf.Rect(56, 56, 540, 760), "Good document content here. " * 20, fontsize=11)
good_bytes = doc.tobytes()
doc.close()

records, errors = load_and_chunk_many(
    [("broken.pdf", b"garbage"), ("good.pdf", good_bytes), ("blank.pdf", empty_bytes)]
)
print(f"  mixed batch -> {len(records)} chunks from the good file, "
      f"{len(errors)} error(s)")
assert len(records) > 0
assert len(errors) == 2
assert all(r["filename"] == "good.pdf" for r in records)
print("  partial failure handled: good file still indexed")

print("\nALL EDGE CASES PASSED")
