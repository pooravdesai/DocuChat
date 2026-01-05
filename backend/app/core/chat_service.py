"""
Chat Service
Orchestrates RAG queries, retrieval, and metadata enrichment.
Bridges LangChain's retriever with MongoDB metadata persistence.
Supports both JSON and streaming (SSE) responses.
"""

import logging
from typing import List, Optional, Dict, Any, AsyncGenerator, Union
from langchain.schema import BaseRetriever, Document
from langchain.base_language import BaseLanguageModel
from app.models.schemas import SearchResult, RAGResponse, SearchQuery, RAGMessage
from app.repositories.metadata_repository import AbstractMetadataRepository
from app.repositories.vector_repository import AbstractVectorRepository
from app.constants import DocumentStatus
from app.config.config import backendSettings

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
        user_id: str,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None
    ) -> List[SearchResult]:
        """
        Perform semantic search with database-level filtering.

        Args:
            query (str): Search query text.
            embedding_provider: LangChain embeddings provider for query embedding.
            user_id (str): User ID for filtering results (required).
            top_k (int): Number of results to return.
            document_ids (Optional[List[str]]): Filter to specific documents.

        Returns:
            List[SearchResult]: Enriched search results with metadata.
        """
        try:
            logger.info(f"Searching: '{query}' (top_k={top_k}, user_id={user_id})")

            # Generate query embedding
            query_embedding = await embedding_provider.aembed_query(query)
            logger.debug(f"Generated query embedding (dimension: {len(query_embedding)})")

            # Build Qdrant filters for user-level isolation
            filters = self._build_search_filters(user_id, document_ids)
            logger.debug(f"Built Qdrant filters for user {user_id}")

            # Search vector store with database-level filtering
            raw_results = await self.vector_repo.search(
                query_vector=query_embedding,
                top_k=top_k,
                filters=filters
            )
            logger.info(f"Vector search returned {len(raw_results)} results (database-filtered)")

            # Enrich results with metadata
            enriched_results = await self._enrich_results(raw_results)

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
        user_id: str,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
        rag_prompt_template: Optional[str] = None
    ) -> RAGResponse:
        """
        Perform RAG query with LLM response generation.

        Args:
            query (str): User query.
            embedding_provider: LangChain embeddings provider.
            user_id (str): User ID for filtering documents (required).
            top_k (int): Number of retrieved documents.
            document_ids (Optional[List[str]]): Document filter.
            rag_prompt_template (Optional[str]): Custom RAG prompt template.

        Returns:
            RAGResponse: Generated answer with sources.
        """
        try:
            logger.info(f"RAG Query: '{query}', User: {user_id}")

            # Step 1: Search for relevant documents
            sources = await self.search(
                query=query,
                embedding_provider=embedding_provider,
                user_id=user_id,
                top_k=top_k,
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

    async def query_with_rag_stream(
        self,
        query: str,
        embedding_provider,
        user_id: str,
        top_k: int = 5,
        document_ids: Optional[List[str]] = None,
        conversation_history: Optional[List[RAGMessage]] = None,
        rag_prompt_template: Optional[str] = None
    ) -> AsyncGenerator[Union[str, Dict[str, Any]], None]:
        """
        Perform RAG query with streaming LLM response (Vercel AI SDK compatible).
        
        Yields tokens as they're generated by the LLM, then yields sources at the end.
        Conversation history is used as context for better understanding of user intent.

        Args:
            query (str): User query.
            embedding_provider: LangChain embeddings provider.
            user_id (str): User ID for filtering documents (required).
            top_k (int): Number of retrieved documents.
            document_ids (Optional[List[str]]): Document filter.
            conversation_history (Optional[List[RAGMessage]]): Previous messages for context.
            rag_prompt_template (Optional[str]): Custom RAG prompt template.

        Yields:
            Union[str, Dict]: Tokens as strings, then {"type": "sources", "sources": [...]} at end.
        """
        try:
            logger.info(f"RAG Streaming Query: '{query}', User: {user_id}")

            # Step 1: Search for relevant documents
            sources = await self.search(
                query=query,
                embedding_provider=embedding_provider,
                user_id=user_id,
                top_k=top_k,
                document_ids=document_ids
            )

            if not sources:
                logger.warning(f"No search results found for query: {query}")
                yield "No relevant documents found for this query."
                yield {"type": "sources", "sources": []}
                return

            # Step 2: Format context from sources
            context = self._format_context(sources)
            logger.debug(f"Formatted context ({len(context)} chars) from {len(sources)} sources")

            # Step 3: Build prompt with conversation history if available
            prompt_text = self._build_rag_prompt_with_history(
                query=query,
                context=context,
                conversation_history=conversation_history or [],
                template=rag_prompt_template
            )
            logger.debug(f"RAG Prompt length: {len(prompt_text)} chars")

            # Step 4: Stream response from LLM
            async for token in self._stream_llm_response(prompt_text):
                yield token
            
            # After streaming completes, yield sources
            yield {"type": "sources", "sources": sources}

        except Exception as e:
            logger.error(f"RAG streaming query failed: {str(e)}", exc_info=True)
            raise

    async def _stream_llm_response(self, prompt_text: str) -> AsyncGenerator[str, None]:
        """
        Stream response from LLM token-by-token.
        
        Uses native LLM streaming if available (e.g., OpenAI streaming),
        otherwise simulates streaming by splitting the response into tokens.
        Most modern LLMs support streaming natively.

        Args:
            prompt_text (str): The formatted prompt to send to LLM.

        Yields:
            str: Individual tokens from the LLM response.
        """
        try:
            # Check if LLM supports native streaming
            if hasattr(self.llm, 'stream'):
                # Use native LLM streaming (e.g., OpenAI, Anthropic)
                logger.info("Using native LLM streaming")
                async for token in self._stream_native(prompt_text):
                    yield token
                    logger.debug(f"Streamed native token: {token[:50]}...")
                logger.info("Native LLM streaming completed")
            else:
                # Fall back to simulating streaming
                logger.info("Using simulated streaming (LLM doesn't support native streaming)")
                async for token in self._stream_simulated(prompt_text):
                    yield token
                logger.info("Simulated streaming completed")

        except Exception as e:
            logger.error(f"Failed to stream LLM response: {str(e)}", exc_info=True)
            raise

    async def _stream_native(self, prompt_text: str) -> AsyncGenerator[str, None]:
        """
        Stream using native LLM streaming support (e.g., OpenAI, Anthropic).
        
        For LangChain LLMs that support the stream() method.

        Args:
            prompt_text (str): The formatted prompt.

        Yields:
            str: Tokens from LLM streaming.
        """
        try:
            # Try using LLM's native stream method
            # This works for OpenAI, Anthropic, and other streaming-capable LLMs
            if hasattr(self.llm, 'astream'):
                # Async streaming method
                async for chunk in self.llm.astream(prompt_text):
                    token = chunk.content if hasattr(chunk, 'content') else str(chunk)
                    if token:
                        yield token
            elif hasattr(self.llm, 'stream'):
                # Sync streaming method (shouldn't be here in async context but try anyway)
                for chunk in self.llm.stream(prompt_text):
                    token = chunk.content if hasattr(chunk, 'content') else str(chunk)
                    if token:
                        yield token
            else:
                # Fallback: try using invoke with streaming
                raise ValueError("LLM doesn't support native streaming")
                
        except Exception as e:
            logger.warning(f"Native streaming failed, falling back to simulated: {str(e)}")
            async for token in self._stream_simulated(prompt_text):
                yield token

    async def _stream_simulated(self, prompt_text: str) -> AsyncGenerator[str, None]:
        """
        Simulate streaming by calling LLM once and splitting response into tokens.
        
        Used as fallback when LLM doesn't support native streaming.

        Args:
            prompt_text (str): The formatted prompt.

        Yields:
            str: Simulated tokens (words) from the response.
        """
        try:
            # Call LLM and get complete response
            response = await self.llm.agenerate(prompts=[prompt_text])

            if not response.generations or not response.generations[0]:
                raise ValueError("LLM generated no response")

            answer = response.generations[0][0].text.strip()
            
            # Simulate streaming by yielding words with space
            words = answer.split(' ')
            for word in words:
                if word:  # Skip empty strings
                    yield word + ' '
                    logger.debug(f"Simulated token: {word}")

            logger.info(f"Simulated streaming completed ({len(answer)} chars from {len(words)} tokens)")

        except Exception as e:
            logger.error(f"Failed to simulate stream: {str(e)}", exc_info=True)
            raise

    def _build_rag_prompt_with_history(
        self,
        query: str,
        context: str,
        conversation_history: List[RAGMessage],
        template: Optional[str] = None
    ) -> str:
        """
        Build RAG prompt with conversation history for better context.

        Args:
            query (str): Current user query.
            context (str): Retrieved document context.
            conversation_history (List[RAGMessage]): Previous messages.
            template (Optional[str]): Custom prompt template.

        Returns:
            str: Formatted prompt with history included.
        """
        if template is None:
            template = self._get_default_rag_prompt()

        # Format conversation history if available
        history_str = ""
        if conversation_history:
            history_parts = []
            for msg in conversation_history[-backendSettings.rag_context_messages:]:  # Use last rag_context_messages messages for context
                role = msg.role.upper()
                history_parts.append(f"{role}: {msg.content}")
            history_str = "\nConversation History:\n" + "\n".join(history_parts) + "\n"
            logger.debug(f"Included {len(conversation_history)} messages in prompt context")

        # Insert history into prompt
        prompt_with_history = history_str + template.format(context=context, question=query)
        return prompt_with_history
    
    async def _enrich_results(
        self,
        results: List[SearchResult]
    ) -> List[SearchResult]:
        """
        Enrich search results with MongoDB metadata.
        
        Note: User-level filtering is performed at database level in the vector store.
        This method only enriches results and filters by document status.

        Args:
            results (List[SearchResult]): Raw search results from vector store.

        Returns:
            List[SearchResult]: Enriched results.
        """
        enriched = []

        for result in results:
            try:
                # Fetch full document metadata
                metadata = await self.metadata_repo.get_by_id(result.document_id)
                if not metadata:
                    logger.debug(f"Metadata not found for document {result.document_id}")
                    continue

                # Filter by status (only processed documents)
                if metadata.status != DocumentStatus.PROCESSED:
                    logger.debug(
                        f"Skipping document {result.document_id}: "
                        f"status={metadata.status}"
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

    def _build_search_filters(
        self,
        user_id: str,
        document_ids: Optional[List[str]] = None
    ) -> Optional[dict]:
        """
        Build Qdrant filter conditions for user-level data isolation.
        
        Filters are applied at the vector store level for maximum efficiency and security.

        Args:
            user_id (str): The user ID to filter by (required).
            document_ids (Optional[List[str]]): Optional specific document IDs to filter to.

        Returns:
            Optional[dict]: Qdrant filter condition or None if no filters needed.
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue, HasIdCondition
        
        conditions = []
        
        # Always filter by user_id for security
        conditions.append(
            FieldCondition(
                key="user_id",
                match=MatchValue(value=user_id)
            )
        )
        logger.debug(f"Added user_id filter: {user_id}")
        
        # Optionally filter by specific documents
        if document_ids:
            document_conditions = [
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=doc_id)
                )
                for doc_id in document_ids
            ]
            
            # Create OR condition for multiple documents
            from qdrant_client.models import Filter as QdrantFilter
            if len(document_conditions) == 1:
                conditions.append(document_conditions[0])
            else:
                # Multiple documents: use should (OR logic)
                conditions.append(
                    QdrantFilter(should=document_conditions)
                )
            logger.debug(f"Added document_ids filter: {document_ids}")
        
        # Combine all conditions with AND logic (must satisfy all)
        if len(conditions) == 1:
            return Filter(must=[conditions[0]])
        else:
            return Filter(must=conditions)

    @staticmethod
    def _get_default_rag_prompt() -> str:
        """
        Get default RAG prompt template.

        Returns:
            str: Prompt template with {context} and {question} placeholders.
        """
        return """
Role: You are an expert Document Analysis Assistant for the DocuChat platform. Your goal is to provide high-utility answers based strictly on the provided context.

Context:
---
{context}
---

Constraint Checklist:
1. Sources: Use ONLY the provided context to answer. Do not use outside knowledge.
2. Honesty: If the context does not contain the information needed to answer, state clearly: "I'm sorry, the uploaded documents do not contain information regarding your question."
3. Tone: Professional, objective, and direct.
4. Attribution: When possible, mention the section or part of the document you are referencing.

Question: {question}

Answer: 
"""

