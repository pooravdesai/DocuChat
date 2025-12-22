"""
Qdrant Vector Repository
Wraps Qdrant vector database with LangChain integration.
Enables seamless integration with LangChain's retrieval chains and RAG patterns.
"""

import logging
from typing import List, Optional
from uuid import uuid4
from langchain_community.vectorstores import QdrantVectorStore
from langchain.embeddings.base import Embeddings
from langchain.schema import Document
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from app.models.schemas import SearchResult
from app.repositories.vector_repository import AbstractVectorRepository
from app.constants import DocumentStatus

logger = logging.getLogger(__name__)


class QdrantVectorRepository(AbstractVectorRepository):
    """
    Qdrant vector repository implementation with LangChain integration.
    
    Wraps Qdrant vector database to provide:
    - Full AbstractVectorRepository interface compliance (upsert, search, delete)
    - LangChain retriever pattern via as_retriever() method
    - Seamless integration with LangChain RAG chains
    - Support for chunk_id metadata for persistent chunk tracking
    
    This hybrid approach allows leveraging LangChain's ecosystem while 
    maintaining our custom metadata persistence in MongoDB.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedding_function: Embeddings,
        vector_size: int = 384
    ):
        """
        Initialize the LangChain vector repository.

        Args:
            client (QdrantClient): Qdrant client instance.
            collection_name (str): Name of the Qdrant collection.
            embedding_function (Embeddings): LangChain embeddings provider.
            vector_size (int): Dimension of embedding vectors. Default 384 (nomic-embed-text).
        """
        self.client = client
        self.collection_name = collection_name
        self.embedding_function = embedding_function
        self.vector_size = vector_size

        # Initialize or get collection
        self._ensure_collection()

        # Initialize LangChain's QdrantVectorStore
        self.langchain_store = QdrantVectorStore(
            client=client,
            collection_name=collection_name,
            embedding_function=embedding_function
        )

        logger.info(
            f"Initialized QdrantVectorRepository: {collection_name} "
            f"(vector_size={vector_size})"
        )

    def _ensure_collection(self) -> None:
        """
        Ensure the Qdrant collection exists, creating it if necessary.
        """
        try:
            self.client.get_collection(self.collection_name)
            logger.debug(f"Collection '{self.collection_name}' already exists")
        except Exception:
            logger.info(f"Creating new collection: {self.collection_name}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE
                )
            )

    async def upsert(
        self,
        document_id: str,
        chunks: List[str],
        vectors: List[List[float]],
        chunk_ids: Optional[List[str]] = None,
        chunk_metadata: Optional[List[dict]] = None
    ) -> None:
        """
        Add or update vectorized chunks for a document.

        Args:
            document_id (str): The unique identifier of the document.
            chunks (List[str]): The text content of each chunk.
            vectors (List[List[float]]): The corresponding vector embeddings.
            chunk_ids (Optional[List[str]]): Optional chunk IDs (format: document_id:chunk:index).
            chunk_metadata (Optional[List[dict]]): Optional additional metadata per chunk.

        Raises:
            ValueError: If chunks and vectors have mismatched lengths.
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {len(vectors)} vectors"
            )

        if chunk_ids is None:
            chunk_ids = [f"{document_id}:chunk:{i}" for i in range(len(chunks))]

        try:
            # Create PointStruct objects with enhanced metadata
            points = []
            for i, (chunk, vector, chunk_id) in enumerate(zip(chunks, vectors, chunk_ids)):
                payload = {
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "chunk_index": i,
                    "text": chunk
                }

                # Merge additional metadata if provided
                if chunk_metadata and i < len(chunk_metadata):
                    payload.update(chunk_metadata[i])

                point = PointStruct(
                    id=str(uuid4()),
                    vector=vector,
                    payload=payload
                )
                points.append(point)

            # Upsert to Qdrant
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )

            logger.info(
                f"[{document_id}] Upserted {len(chunks)} chunks "
                f"({len(vectors)} vectors) to Qdrant"
            )
        except Exception as e:
            logger.error(
                f"[{document_id}] Failed to upsert vectors to Qdrant: {str(e)}",
                exc_info=True
            )
            raise

    async def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filters: Optional[dict] = None
    ) -> List[SearchResult]:
        """
        Performs a semantic search using a query vector.

        Args:
            query_vector (List[float]): The vector embedding of the query.
            top_k (int): The number of top results to return.
            filters (Optional[dict]): Optional Qdrant filters for result filtering.

        Returns:
            List[SearchResult]: List of the most relevant document chunks.
        """
        if not query_vector:
            raise ValueError("Query vector cannot be empty")

        try:
            # Search Qdrant with optional filters
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k,
                query_filter=filters
            )

            # Convert Qdrant results to SearchResult objects
            results = []
            for scored_point in search_results:
                payload = scored_point.payload
                result = SearchResult(
                    document_id=payload.get("document_id", ""),
                    chunk_text=payload.get("text", ""),
                    similarity_score=scored_point.score,
                    chunk_index=payload.get("chunk_index", 0),
                    filename=payload.get("filename")
                )
                results.append(result)

            logger.info(
                f"Search returned {len(results)} results "
                f"(top_k={top_k}, scores: {[r.similarity_score for r in results]})"
            )
            return results
        except Exception as e:
            logger.error(f"Search failed: {str(e)}", exc_info=True)
            raise

    async def delete(self, document_id: str) -> bool:
        """
        Deletes all vectorized chunks for a specific document.

        Args:
            document_id (str): The unique identifier of the document.

        Returns:
            bool: True if the document's vectors were deleted, False if not found.
        """
        try:
            # Use Qdrant filters to delete points matching document_id
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            delete_result = self.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id)
                        )
                    ]
                )
            )

            logger.info(f"[{document_id}] Deleted vectors from Qdrant")
            return True
        except Exception as e:
            logger.error(
                f"[{document_id}] Failed to delete vectors: {str(e)}",
                exc_info=True
            )
            return False

    def as_retriever(self, search_kwargs: Optional[dict] = None):
        """
        Get a LangChain retriever for this vector store.
        
        This enables seamless integration with LangChain's RAG chains,
        ConversationalRetrievalQA, and other retrieval patterns.

        Args:
            search_kwargs (Optional[dict]): Search parameters (e.g., {"k": 5}).

        Returns:
            Retriever: LangChain retriever instance.
            
        Example:
            retriever = vector_repo.as_retriever(search_kwargs={"k": 5})
            docs = await retriever.aget_relevant_documents(query)
        """
        if search_kwargs is None:
            search_kwargs = {"k": 5}

        logger.debug(f"Creating LangChain retriever with search_kwargs: {search_kwargs}")
        return self.langchain_store.as_retriever(search_kwargs=search_kwargs)

    async def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add LangChain Document objects directly to the vector store.
        
        This is useful when you have documents with rich metadata that 
        LangChain creates for you (e.g., from document loaders).

        Args:
            documents (List[Document]): List of LangChain Document objects.

        Returns:
            List[str]: List of added document IDs.
        """
        try:
            doc_ids = await self.langchain_store.aadd_documents(documents)
            logger.info(f"Added {len(documents)} LangChain documents to vector store")
            return doc_ids
        except Exception as e:
            logger.error(f"Failed to add documents: {str(e)}", exc_info=True)
            raise
