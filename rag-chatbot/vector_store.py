"""
vector_store.py
===============

RAG PIPELINE STEPS 4 + 5:  store vectors in Qdrant, then search them.

Qdrant is a vector database. Instead of "find rows WHERE title = 'x'", it
answers "find the points whose vector is *closest* to this one". That single
capability is the retrieval half of RAG.

Each Qdrant "point" we store has three parts:

    id      -> a unique identifier (a UUID)
    vector  -> the 384 floats from embeddings.py
    payload -> arbitrary JSON we attach: the chunk text, filename, page

The payload is why search results can be shown to the user with a citation:
Qdrant hands the original text straight back to us.

Two ways to run Qdrant are supported:

  * "local"  -- embedded mode. Qdrant runs inside this Python process and
                persists to a folder on disk. No Docker required, which
                makes the demo trivial to start.
  * "server" -- a real Qdrant instance (usually `docker run qdrant/qdrant`)
                reached over HTTP at localhost:6333.

The rest of the app does not care which one is in use.
"""

from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient, models

COLLECTION_NAME = "pdf_chunks"

# Where embedded ("local") Qdrant keeps its files, relative to this project.
LOCAL_QDRANT_PATH = "data/qdrant_storage"

DEFAULT_SERVER_URL = "http://localhost:6333"


class VectorStoreError(Exception):
    """Raised when Qdrant cannot be reached or a query fails."""


class VectorStore:
    """Everything this app needs from Qdrant, in four methods."""

    def __init__(
        self,
        vector_size: int,
        mode: str = "local",
        url: str = DEFAULT_SERVER_URL,
        api_key: str | None = None,
        path: str = LOCAL_QDRANT_PATH,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        """
        Connect to Qdrant and make sure our collection exists.

        Args:
            vector_size: must match the embedding model's output size.
                Qdrant rejects any vector of a different length, which is a
                useful safety net against mixing up embedding models.
            mode: "local" (embedded, on-disk) or "server" (HTTP).
        """
        self.vector_size = vector_size
        self.collection_name = collection_name
        self.mode = mode

        try:
            if mode == "local":
                # Embedded Qdrant: one process may hold this folder at a time.
                self.client = QdrantClient(path=path)
            else:
                self.client = QdrantClient(url=url, api_key=api_key, timeout=30)
        except Exception as exc:
            raise VectorStoreError(
                f"Could not connect to Qdrant in '{mode}' mode: {exc}"
            ) from exc

        self.ensure_collection()

    # -----------------------------------------------------------------
    # STEP 4a: create the collection if it does not exist yet
    # -----------------------------------------------------------------
    def ensure_collection(self) -> None:
        """
        Create the collection on first use, and validate it on later runs.

        A Qdrant collection is fixed at creation time to one vector size and
        one distance metric, so this is where we lock in:
            size     = 384          (all-MiniLM-L6-v2)
            distance = COSINE       (compare direction, ignore magnitude)
        """
        try:
            if not self.client.collection_exists(self.collection_name):
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                    ),
                )
                return

            # The collection already exists (e.g. from a previous run).
            # Guard against the classic bug of pointing a 384-dim model at a
            # collection that was built for a different model.
            info = self.client.get_collection(self.collection_name)
            existing_size = info.config.params.vectors.size  # type: ignore[union-attr]
            if existing_size != self.vector_size:
                raise VectorStoreError(
                    f"Collection '{self.collection_name}' stores {existing_size}-dim "
                    f"vectors but the embedding model produces {self.vector_size}-dim "
                    "vectors. Delete the collection (use 'Reset index' in the sidebar) "
                    "or choose a different collection name."
                )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Qdrant collection check failed: {exc}"
            ) from exc

    # -----------------------------------------------------------------
    # STEP 4b: write chunks + vectors into Qdrant
    # -----------------------------------------------------------------
    def add_chunks(
        self,
        records: list[dict[str, Any]],
        vectors: list[list[float]],
        batch_size: int = 128,
    ) -> int:
        """
        Upsert one point per chunk.

        `records` and `vectors` are parallel lists: `vectors[i]` is the
        embedding of `records[i]["text"]`.

        Returns the number of points written.
        """
        if len(records) != len(vectors):
            raise VectorStoreError(
                f"Got {len(records)} chunks but {len(vectors)} vectors -- "
                "they must be the same length."
            )
        if not records:
            return 0

        points = [
            models.PointStruct(
                # A random UUID keeps ids unique across uploads and re-runs.
                id=str(uuid.uuid4()),
                vector=vector,
                # The payload travels with the vector and comes back with
                # every search hit -- this is what makes citations possible.
                payload={
                    "text": record["text"],
                    "filename": record["filename"],
                    "page": record["page"],
                    "chunk_index": record["chunk_index"],
                },
            )
            for record, vector in zip(records, vectors)
        ]

        try:
            # Upload in batches so a very large PDF does not become one
            # enormous HTTP request.
            for start in range(0, len(points), batch_size):
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points[start : start + batch_size],
                    wait=True,  # block until Qdrant has indexed them
                )
        except Exception as exc:
            raise VectorStoreError(f"Writing chunks to Qdrant failed: {exc}") from exc

        return len(points)

    # -----------------------------------------------------------------
    # STEP 5: similarity search
    # -----------------------------------------------------------------
    def search(
        self,
        query_vector: list[float],
        top_k: int = 4,
        score_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Find the `top_k` chunks whose vectors are closest to `query_vector`.

        Because the collection uses COSINE distance and every vector is
        normalised, the returned `score` is the cosine similarity:
            1.0  = identical direction / meaning
            0.0  = unrelated
        For short questions against real documents, ~0.3+ is usually a
        genuine topical match.

        Returns a list of plain dicts: `text`, `filename`, `page`, `score`.
        """
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                with_payload=True,
                score_threshold=score_threshold,
            )
        except Exception as exc:
            raise VectorStoreError(f"Qdrant search failed: {exc}") from exc

        hits: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                {
                    "text": payload.get("text", ""),
                    "filename": payload.get("filename", "unknown"),
                    "page": payload.get("page", "?"),
                    "chunk_index": payload.get("chunk_index", 0),
                    "score": float(point.score),
                }
            )
        return hits

    # -----------------------------------------------------------------
    # Housekeeping
    # -----------------------------------------------------------------
    def count(self) -> int:
        """How many chunks are currently indexed."""
        try:
            return int(
                self.client.count(self.collection_name, exact=True).count
            )
        except Exception:
            # A missing collection simply means "nothing indexed yet".
            return 0

    def indexed_filenames(self) -> list[str]:
        """
        List the distinct filenames already in the index.

        Implemented with `scroll` (Qdrant's paged "read everything" API)
        because this demo indexes at most a few thousand chunks. A production
        app would keep this list in its own metadata table instead.
        """
        names: set[str] = set()
        offset = None
        try:
            while True:
                points, offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=256,
                    offset=offset,
                    with_payload=["filename"],
                    with_vectors=False,
                )
                for point in points:
                    if point.payload:
                        names.add(str(point.payload.get("filename", "unknown")))
                if offset is None:
                    break
        except Exception:
            return sorted(names)
        return sorted(names)

    def close(self) -> None:
        """
        Release the Qdrant client.

        Worth calling in scripts: in embedded mode the client holds a lock
        file, and if it is only released by the garbage collector during
        interpreter shutdown, qdrant-client's `__del__` can raise a noisy
        (harmless) traceback on Windows. Streamlit keeps the client alive for
        the whole session, so the UI never needs this.
        """
        try:
            self.client.close()
        except Exception:
            pass  # already closed, or shutting down anyway

    def reset(self) -> None:
        """
        Delete every indexed chunk, leaving an empty collection behind.

        Note the order of operations. Dropping and recreating the collection
        is NOT enough in embedded ("local") mode: qdrant-client keeps the old
        on-disk points and they reappear under the recreated collection. So
        we first delete all points with a match-all filter -- which does work
        in both modes -- and only then recreate the collection so the schema
        is rebuilt from scratch.
        """
        try:
            # An empty `Filter()` matches every point in the collection.
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=models.Filter()),
                wait=True,
            )
            self.client.delete_collection(self.collection_name)
        except Exception as exc:
            raise VectorStoreError(f"Could not clear the collection: {exc}") from exc

        self.ensure_collection()
