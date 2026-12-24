"""Check the Qdrant guards: dimension mismatch, mismatched list lengths, empty search."""

import shutil
import tempfile

from vector_store import VectorStore, VectorStoreError

d = tempfile.mkdtemp()
try:
    store = VectorStore(vector_size=384, mode="local", path=d, collection_name="guard")
    print("created collection, count =", store.count())

    # searching an empty collection must simply return nothing
    print("search on empty collection ->", store.search([0.0] * 384, top_k=3))

    # mismatched records/vectors
    try:
        store.add_chunks(
            [{"text": "a", "filename": "f", "page": 1, "chunk_index": 0}],
            [[0.0] * 384, [1.0] * 384],
        )
        raise SystemExit("expected VectorStoreError for length mismatch")
    except VectorStoreError as exc:
        print("length mismatch ->", exc)

    # empty input is a no-op, not an error
    print("add_chunks([], []) ->", store.add_chunks([], []))

    # wrong-size vector must be rejected by Qdrant
    try:
        store.add_chunks(
            [{"text": "a", "filename": "f", "page": 1, "chunk_index": 0}],
            [[0.0] * 128],
        )
        raise SystemExit("expected VectorStoreError for wrong vector size")
    except VectorStoreError as exc:
        print("wrong vector size ->", str(exc)[:110])

    # now reopen the SAME collection with a different embedding dimension
    try:
        VectorStore(vector_size=768, mode="local", path=d, collection_name="guard")
        raise SystemExit("expected VectorStoreError for dimension mismatch")
    except VectorStoreError as exc:
        print("dimension mismatch ->", str(exc)[:150])

    print("\nSTORE GUARDS PASSED")
finally:
    shutil.rmtree(d, ignore_errors=True)
