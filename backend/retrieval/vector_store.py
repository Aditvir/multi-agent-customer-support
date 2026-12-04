"""
Vector store: Qdrant in local mode.

qdrant-client supports a "local mode" that runs entirely in-process - no Qdrant server or
Docker required, same client API as talking to a real Qdrant server. This lets us use the
exact database the project report specifies (Qdrant) without needing Docker, which isn't
available in this sandbox (see docs/LIMITATIONS.md).

We use local mode's in-memory variant (`:memory:`) rather than on-disk storage. Every
caller of VectorStore.rebuild() (app startup, scripts/build_index.py, each test module)
already does a full rebuild from the knowledge_documents table, so on-disk persistence
between runs provides no benefit at this corpus size - and on-disk local mode takes an
exclusive file lock that caused real lock-contention errors when multiple processes
(the test suite's separate modules) pointed at the same path. In-memory mode sidesteps
that entirely. If the knowledge base grows large enough that a full rebuild-on-startup
becomes slow, switching to a real Qdrant server (QDRANT_URL) is the documented next step,
at which point on-disk/server persistence becomes worth the added complexity.
"""
from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from backend.core.config import settings
from backend.core.logging import get_logger
from backend.retrieval.embeddings import embed_query, embed_texts, embedding_dimension

logger = get_logger(__name__)


class VectorStore:
    def __init__(self) -> None:
        self._client = QdrantClient(location=":memory:")
        self._collection = settings.qdrant_collection

    def rebuild(self, documents: list[dict]) -> None:
        """Fully rebuilds the collection from the given documents.
        documents: list of dicts with 'id', 'category', 'title', 'content'."""
        dim = embedding_dimension()
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
        )

        texts = [f"{doc['title']}. {doc['content']}" for doc in documents]
        vectors = embed_texts(texts)
        points = [
            qmodels.PointStruct(
                id=doc["id"],
                vector=vector,
                payload={"category": doc["category"], "title": doc["title"], "content": doc["content"]},
            )
            for doc, vector in zip(documents, vectors)
        ]
        self._client.upsert(collection_name=self._collection, points=points)
        logger.info("vector_index_built", count=len(points), dimensions=dim)

    def search(self, query: str, top_k: int = 5) -> dict[int, float]:
        """Returns {document_id: cosine_similarity_score} for the top_k nearest neighbors."""
        query_vector = embed_query(query)
        results = self._client.query_points(
            collection_name=self._collection, query=query_vector, limit=top_k
        ).points
        return {int(point.id): float(point.score) for point in results}
