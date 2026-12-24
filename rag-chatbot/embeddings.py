"""
embeddings.py
=============

RAG PIPELINE STEP 3:  text  ->  vector.

An "embedding" is just a list of floats that represents the *meaning* of a
piece of text. Two texts about the same topic end up as two vectors that
point in almost the same direction, which is exactly what lets us search by
meaning instead of by keyword.

We use `sentence-transformers/all-MiniLM-L6-v2`:
  * 384 dimensions  (small and fast)
  * runs on CPU     (no GPU and no API key needed)
  * reads at most 256 word-pieces per text -- which is why we chunk first

Both the documents and the user's question go through this same model. That
is essential: you can only compare two vectors if they live in the same
vector space.
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# all-MiniLM-L6-v2 always outputs 384 numbers per text. The Qdrant collection
# must be created with exactly this size, so we read it from the model at
# runtime rather than trusting a hard-coded constant.
FALLBACK_VECTOR_SIZE = 384


class Embedder:
    """
    A thin wrapper around the sentence-transformer model.

    The model weights are ~90 MB and take a second or two to load, so the app
    creates exactly one `Embedder` and reuses it (see `st.cache_resource` in
    app.py).
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        # The first run downloads the model from the Hugging Face Hub and
        # caches it in ~/.cache/huggingface. Every later run is offline.
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    @property
    def vector_size(self) -> int:
        """
        How many numbers are in one embedding (384 for all-MiniLM-L6-v2).

        Read from the model rather than hard-coded, so swapping the embedding
        model automatically gives Qdrant the right vector size.

        sentence-transformers 6 renamed this method, so we check for the new
        name first and fall back to the old one.
        """
        for method_name in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
            method = getattr(self.model, method_name, None)
            if method is not None:
                size = method()
                if size:
                    return int(size)
        return FALLBACK_VECTOR_SIZE

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
        progress_callback=None,
    ) -> list[list[float]]:
        """
        Embed many chunks at once (used while indexing a PDF).

        Batching matters: encoding 500 chunks in batches of 32 is far faster
        than 500 separate calls, because the whole batch goes through the
        neural network in one matrix multiplication.

        `normalize_embeddings=True` scales every vector to length 1. With
        unit-length vectors, cosine similarity and the dot product become the
        same operation, which makes Qdrant's cosine search both exact and
        fast.

        Args:
            progress_callback: optional `fn(done, total)` so the UI can draw
                a progress bar while a large PDF is being embedded.
        """
        if not texts:
            return []

        vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]

            batch_vectors = self.model.encode(
                batch,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors.extend(vector.tolist() for vector in batch_vectors)

            if progress_callback is not None:
                progress_callback(len(vectors), len(texts))

        return vectors

    def embed_query(self, text: str) -> list[float]:
        """
        Embed a single question (used at query time).

        Deliberately the *same* model and the *same* normalisation as
        `embed_documents` -- a question embedded by a different model could
        not be compared against the stored document vectors.
        """
        vector = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()
