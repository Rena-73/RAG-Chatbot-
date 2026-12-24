"""
smoke_test.py
=============

End-to-end check of the RAG pipeline WITHOUT the Streamlit UI.

It builds a small PDF in memory, runs the full pipeline
(extract -> chunk -> embed -> Qdrant -> search -> prompt -> FLAN-T5), and
prints what happens at each stage. Useful for verifying the install and for
seeing the internals in plain text.

Run with:  python smoke_test.py
"""

from __future__ import annotations

import shutil
import tempfile

import pymupdf

from document_loader import load_and_chunk_many
from embeddings import Embedder
from qa_engine import NO_ANSWER_MESSAGE, QAEngine
from vector_store import VectorStore

SAMPLE_PAGES = [
    (
        "Zentro Cloud Platform - Employee Handbook\n\n"
        "Section 1: Working hours. Core working hours at Zentro are 10:00 to "
        "16:00 local time. Employees may start any time between 07:00 and "
        "10:00. Every employee is entitled to 24 days of paid annual leave "
        "per calendar year, plus public holidays observed in their country of "
        "residence.\n\n"
        "Section 2: Remote work. Employees may work remotely up to three days "
        "per week without prior approval. Fully remote arrangements require "
        "written sign-off from the department head and are reviewed every six "
        "months."
    ),
    (
        "Section 3: Equipment budget. Each employee receives a home-office "
        "equipment budget of 1,200 EUR, refreshed every three years. The "
        "budget covers desks, chairs, monitors and headsets, but not personal "
        "phone contracts.\n\n"
        "Section 4: Training. Zentro reimburses up to 2,000 EUR per year for "
        "job-related courses, books and conference tickets. Requests above "
        "500 EUR need manager approval before purchase."
    ),
]


def build_sample_pdf() -> bytes:
    """Create a small two-page PDF in memory so the test needs no fixtures."""
    document = pymupdf.open()
    for text in SAMPLE_PAGES:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(56, 56, 540, 760), text, fontsize=11)
    data = document.tobytes()
    document.close()
    return data


def main() -> None:
    temporary_directory = tempfile.mkdtemp(prefix="rag_smoke_")

    try:
        # --- STEP 1 + 2: PDF -> chunks -----------------------------------
        print("=" * 72)
        print("STEP 1-2  PDF -> text -> chunks")
        pdf_bytes = build_sample_pdf()
        records, errors = load_and_chunk_many([("handbook.pdf", pdf_bytes)])
        assert not errors, errors
        assert records, "no chunks produced"
        print(f"  {len(records)} chunks from "
              f"{len({r['page'] for r in records})} page(s)")
        for record in records:
            print(f"    page {record['page']} chunk {record['chunk_index']}: "
                  f"{record['text'][:70]}...")

        # --- STEP 3: chunks -> vectors -----------------------------------
        print("\nSTEP 3    chunks -> embeddings")
        embedder = Embedder()
        vectors = embedder.embed_documents([r["text"] for r in records])
        print(f"  {len(vectors)} vectors of dimension {len(vectors[0])} "
              f"(model reports {embedder.vector_size})")
        assert len(vectors[0]) == embedder.vector_size

        # --- STEP 4: vectors -> Qdrant -----------------------------------
        print("\nSTEP 4    embeddings -> Qdrant")
        store = VectorStore(
            vector_size=embedder.vector_size,
            mode="local",
            path=temporary_directory,
            collection_name="smoke_test_chunks",
        )
        written = store.add_chunks(records, vectors)
        print(f"  upserted {written} points; collection now holds {store.count()}")
        print(f"  indexed files: {store.indexed_filenames()}")
        assert store.count() == len(records)

        # --- STEPS 5-7: question -> answer -------------------------------
        print("\nSTEP 5-7  question -> search -> prompt -> FLAN-T5")
        engine = QAEngine()

        questions = [
            "How many days of paid annual leave do employees get?",
            "What is the home office equipment budget?",
            "How many days per week can I work remotely?",
            "Who won the 1998 football world cup?",  # should be refused
        ]

        results = {}
        for question in questions:
            result = engine.answer(question, embedder=embedder, store=store, top_k=3)
            results[question] = result
            print("\n  Q:", question)
            print("  A:", result["answer"])
            print("  grounded:", result["grounded"])
            for source in result["sources"]:
                print(f"     - {source['filename']} p.{source['page']} "
                      f"score={source['score']:.3f}")

        # The off-topic question must be refused, not answered.
        off_topic = results["Who won the 1998 football world cup?"]
        assert off_topic["answer"] == NO_ANSWER_MESSAGE, off_topic["answer"]
        assert off_topic["grounded"] is False

        # Show the exact prompt for one grounded question, so the
        # "retrieved context -> prompt" step is visible.
        grounded = results["What is the home office equipment budget?"]
        if grounded["prompt"]:
            print("\n  --- prompt actually sent to FLAN-T5 ---")
            for line in grounded["prompt"].splitlines():
                print("  |", line)

        # --- reset -------------------------------------------------------
        print("\nHousekeeping: reset()")
        store.reset()
        assert store.count() == 0
        print("  collection emptied")

        store.close()

        print("\n" + "=" * 72)
        print("SMOKE TEST PASSED")
    finally:
        shutil.rmtree(temporary_directory, ignore_errors=True)


if __name__ == "__main__":
    main()
