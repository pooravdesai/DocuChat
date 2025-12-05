from typing import List
from uuid import uuid4
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams
from .vector_repository import AbstractVectorRepository, SearchResult
from app.config.config import backend_settings


class QdrantVectorRepository(AbstractVectorRepository):
    """
    Concrete implementation of the vector repository using Qdrant.
    """

    def __init__(self, qdrant_client: QdrantClient, collection_name: str):
        """
        Initialize the repository with a Qdrant client instance.

        Args:
            qdrant_client (QdrantClient): The Qdrant client instance.
            collection_name (str): The name of the Qdrant collection.
        """
        self.client = qdrant_client
        self.collection_name = collection_name
        self.vector_size = backend_settings.QDRANT_VECTOR_SIZE
        self._ensure_collection_exists()

    def _ensure_collection_exists(self) -> None:
        """
        Ensures that the Qdrant collection exists.
        If it doesn't exist, creates it with the appropriate vector configuration.
        """
        try:
            self.client.get_collection(self.collection_name)
        except Exception:
            # Collection doesn't exist, create it
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE)
            )

    async def upsert(
        self,
        document_id: str,
        chunks: List[str],
        vectors: List[List[float]]
    ) -> None:
        """
        Adds or updates vectorized chunks for a document in Qdrant.
        """
        if len(chunks) != len(vectors):
            raise ValueError("Number of chunks must match number of vectors")

        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            point_id = str(uuid4())  # Generate a unique ID for each chunk
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "document_id": document_id,
                        "chunk_index": i,
                        "text": chunk
                    }
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )

    async def search(
        self,
        query_vector: List[float],
        top_k: int = 5
    ) -> List[SearchResult]:
        """
        Performs a semantic search using a query vector in Qdrant.
        """
        search_result = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True
        )

        results = []
        for hit in search_result:
            results.append(
                SearchResult(
                    document_id=hit.payload["document_id"],
                    chunk_text=hit.payload["text"],
                    similarity_score=hit.score
                )
            )

        return results

    async def delete(self, document_id: str) -> bool:
        """
        Deletes all vectorized chunks for a specific document from Qdrant.
        """
        try:
            # Delete all points with the given document_id
            self.client.delete(
                collection_name=self.collection_name,
                points_selector={
                    "filter": {
                        "must": [
                            {
                                "key": "document_id",
                                "match": {"value": document_id}
                            }
                        ]
                    }
                }
            )
            return True
        except Exception:
            return False
