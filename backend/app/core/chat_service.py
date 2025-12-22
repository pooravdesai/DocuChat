"""
Chat Service
Orchestrates RAG queries, retrieval, and metadata enrichment.
Bridges LangChain's retriever with MongoDB metadata persistence.
"""

import logging
from typing import List, Optional, Dict, Any
from langchain.schema import BaseRetriever, Document
from langchain.base_language import BaseLanguageModel
from app.models.schemas import SearchResult, RAGResponse, SearchQuery
from app.repositories.metadata_repository import AbstractMetadataRepository
from app.repositories.vector_repository import AbstractVectorRepository
from app.constants import DocumentStatus

logger = logging.getLogger(__name__)


class ChatService:
    """
    Service layer for chat/RAG operations.
    
    Provides high-level interfaces for:
    - Semantic search with metadata enrichment
    - Query embedding and retrieval
    - RAG response generation with LLM
    - Result filtering by user/status
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: BaseLanguageModel,
        metadata_repo: AbstractMetadataRepository,
        vector_repo: AbstractVectorRepository
    ):
        """
        Initialize the chat service.

        Args:
            retriever (BaseRetriever): LangChain retriever for vector search.
            llm (BaseLanguageModel): LangChain LLM for response generation.
            metadata_repo (AbstractMetadataRepository): Repository for document metadata.
            vector_repo (AbstractVectorRepository): Repository for vector operations.
        """
        self.retriever = retriever
        self.llm = llm
        self.metadata_repo = metadata_repo
        self.vector_repo = vector_repo

        logger.info("Initialized ChatService")

    async def search(
        self,
        query: str,
        embedding_provider,
        top_k: int = 5,
        user_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None
    ) -> List[SearchResult]:
        """
        Perform semantic search with metadata enrichment.

        Args:
            query (str): Search query text.
            embedding_provider: LangChain embeddings provider for query embedding.
            top_k (int): Number of results to return.
            user_id (Optional[str]): Filter results to user's documents.
            document_ids (Optional[List[str]]): Filter to specific documents.

        Returns:
            List[SearchResult]: Enriched search results with metadata.
        """
        try:
            logger.info(f"Searching: '{query}' (top_k={top_k}, user_id={user_id})")

            # Generate query embedding
            query_embedding = await embedding_provider.aembed_query(query)
            logger.debug(f"Generated query embedding (dimension: {len(query_embedding)})")

            # Search vector store
            raw_results = await self.vector_repo.search(
                query_vector=query_embedding,
                top_k=top_k
            )
            logger.info(f"Vector search returned {len(raw_results)} results")

            # Enrich results with metadata and filter
            enriched_results = await self._enrich_results(
                raw_results,
                user_id=user_id,
                document_ids=document_ids
            )

            logger.info(
                f"Enriched results: {len(enriched_results)} documents "
                f"(filtered from {len(raw_results)})"
            )
            return enriched_results

        except Exception as e:
            logger.error(f"Search failed: {str(e)}", exc_info=True)
            raise

    async def query_with_rag(
        self,
        query: str,
        embedding_provider,
        top_k: int = 5,
        user_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        rag_prompt_template: Optional[str] = None
    ) -> RAGResponse:
        """
        Perform RAG query with LLM response generation.

        Args:
            query (str): User query.
            embedding_provider: LangChain embeddings provider.
            top_k (int): Number of retrieved documents.
            user_id (Optional[str]): User filter.
            document_ids (Optional[List[str]]): Document filter.
            rag_prompt_template (Optional[str]): Custom RAG prompt template.

        Returns:
            RAGResponse: Generated answer with sources.
        """
        try:
            logger.info(f"RAG Query: '{query}'")

            # Step 1: Search for relevant documents
            sources = await self.search(
                query=query,
                embedding_provider=embedding_provider,
                top_k=top_k,
                user_id=user_id,
                document_ids=document_ids
            )

            if not sources:
                logger.warning(f"No search results found for query: {query}")
                return RAGResponse(
                    answer="No relevant documents found for this query.",
                    sources=[]
                )

            # Step 2: Format context from sources
            context = self._format_context(sources)
            logger.debug(f"Formatted context ({len(context)} chars) from {len(sources)} sources")

            # Step 3: Generate response using LLM
            answer = await self._generate_answer(
                query=query,
                context=context,
                sources=sources,
                template=rag_prompt_template
            )

            return RAGResponse(
                answer=answer,
                sources=sources
            )

        except Exception as e:
            logger.error(f"RAG query failed: {str(e)}", exc_info=True)
            raise

    async def _enrich_results(
        self,
        results: List[SearchResult],
        user_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None
    ) -> List[SearchResult]:
        """
        Enrich search results with MongoDB metadata.

        Args:
            results (List[SearchResult]): Raw search results.
            user_id (Optional[str]): Filter by user.
            document_ids (Optional[List[str]]): Filter by document IDs.

        Returns:
            List[SearchResult]: Enriched and filtered results.
        """
        enriched = []

        for result in results:
            try:
                # Fetch full document metadata
                metadata = await self.metadata_repo.get_by_id(result.document_id)
                if not metadata:
                    logger.debug(f"Metadata not found for document {result.document_id}")
                    continue

                # Filter by user if specified
                if user_id and metadata.user_id != user_id:
                    logger.debug(
                        f"Skipping document {result.document_id}: "
                        f"user {metadata.user_id} != {user_id}"
                    )
                    continue

                # Filter by status (only processed documents)
                if metadata.status != DocumentStatus.PROCESSED:
                    logger.debug(
                        f"Skipping document {result.document_id}: "
                        f"status={metadata.status}"
                    )
                    continue

                # Filter by specific documents if specified
                if document_ids and result.document_id not in document_ids:
                    logger.debug(
                        f"Skipping document {result.document_id}: "
                        f"not in specified document_ids"
                    )
                    continue

                # Update result with filename from metadata
                result.filename = metadata.filename
                enriched.append(result)

            except Exception as e:
                logger.warning(
                    f"Failed to enrich result for {result.document_id}: {str(e)}"
                )
                continue

        return enriched

    def _format_context(self, sources: List[SearchResult]) -> str:
        """
        Format search results into a context string for LLM.

        Args:
            sources (List[SearchResult]): Search results.

        Returns:
            str: Formatted context.
        """
        context_parts = []

        for i, source in enumerate(sources, 1):
            part = (
                f"[Source {i}: {source.filename}]\n"
                f"{source.chunk_text}\n"
                f"(Similarity: {source.similarity_score:.2f})\n"
            )
            context_parts.append(part)

        return "\n".join(context_parts)

    async def _generate_answer(
        self,
        query: str,
        context: str,
        sources: List[SearchResult],
        template: Optional[str] = None
    ) -> str:
        """
        Generate LLM response given context.

        Args:
            query (str): User query.
            context (str): Retrieved context.
            sources (List[SearchResult]): Source documents.
            template (Optional[str]): Custom prompt template.

        Returns:
            str: Generated answer.
        """
        if template is None:
            template = self._get_default_rag_prompt()

        try:
            # Format prompt
            prompt_text = template.format(context=context, question=query)
            logger.debug(f"RAG Prompt length: {len(prompt_text)} chars")

            # Call LLM
            response = await self.llm.agenerate(prompts=[prompt_text])

            if not response.generations or not response.generations[0]:
                raise ValueError("LLM generated no response")

            answer = response.generations[0][0].text.strip()
            logger.info(f"LLM generated answer ({len(answer)} chars)")

            return answer

        except Exception as e:
            logger.error(f"Failed to generate answer: {str(e)}", exc_info=True)
            raise

    @staticmethod
    def _get_default_rag_prompt() -> str:
        """
        Get default RAG prompt template.

        Returns:
            str: Prompt template with {context} and {question} placeholders.
        """
        return """Based on the following context, answer the question concisely and accurately.

Context:
{context}

Question: {question}

Answer: """
