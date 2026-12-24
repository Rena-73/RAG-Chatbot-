"""Open an existing 384-dim collection with a 768-dim model -> must be rejected."""

import sys

from vector_store import VectorStore, VectorStoreError

path = sys.argv[1]
size = int(sys.argv[2])

try:
    store = VectorStore(vector_size=size, mode="local", path=path, collection_name="guard")
    print(f"opened with vector_size={size}, count={store.count()}")
except VectorStoreError as exc:
    print(f"REJECTED vector_size={size}: {exc}")
