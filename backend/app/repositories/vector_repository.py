from abc import ABC, abstractmethod
from typing import List
from models.schemas import SearchResult


class AbstractVectorRepository(ABC):
    """
    An abstract interface for a vector repository.
    Defines the contract for managing vectorized document chunks for semantic search.
    """

    @abstractmethod
    async def upsert(
        self,
        document_id: str,
        chunks: List[str],
        vectors: List[List[float]]
    ) -> None:
        """
        Adds or updates vectorized chunks for a document.

        Args:
            document_id (str): The unique identifier of the document.
            chunks (List[str]): The text content of each chunk.
            vectors (List[List[float]]): The corresponding vector embeddings for each chunk.
        """
        pass

    @abstractmethod
    async def search(
        self,
        query_vector: List[float],
        top_k: int = 5
    ) -> List[SearchResult]:
        """
        Performs a semantic search using a query vector.

        Args:
            query_vector (List[float]): The vector embedding of the query.
            top_k (int): The number of top results to return.

        Returns:
            List[SearchResult]: A list of the most relevant document chunks.
        """
        pass

    @abstractmethod
    async def delete(self, document_id: str) -> bool:
        """
        Deletes all vectorized chunks for a specific document.

        Args:
            document_id (str): The unique identifier of the document.

        Returns:
            bool: True if the document's vectors were deleted, False if not found.
        """
        pass
