"""
Document Processor
Orchestrates the complete document processing pipeline:
Load → Split → Enrich Metadata
"""

import logging
import os
from typing import List, Optional, Dict, Any
from langchain.schema import Document
from app.core.document_loader_factory import get_document_loader_factory
from app.core.text_splitter_factory import get_text_splitter_factory
from app.constants import DocumentStatus

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    Processes documents through complete pipeline:
    1. Load from file (supports PDF, TXT, extensible)
    2. Split into chunks (recursive by default, configurable per type)
    3. Enrich with custom metadata (document_id, chunk_id, user_id, etc.)
    
    Returns LangChain Document objects ready for embedding and storage.
    """

    def __init__(self):
        """Initialize the document processor with factory instances."""
        self.loader_factory = get_document_loader_factory()
        self.splitter_factory = get_text_splitter_factory()
        logger.debug("Initialized DocumentProcessor")

    async def process_document(
        self,
        file_path: str,
        document_id: str,
        filename: str,
        user_id: Optional[str] = None,
        file_size: Optional[int] = None,
        additional_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        Process a document through complete pipeline.

        Args:
            file_path (str): Path to document file.
            document_id (str): Unique document identifier (UUID).
            filename (str): Original filename from upload.
            user_id (Optional[str]): Document owner ID.
            file_size (Optional[int]): File size in bytes.
            additional_metadata (Optional[Dict[str, Any]]): Extra metadata to include.

        Returns:
            List[Document]: Processed documents with enriched metadata ready for embedding.

        Raises:
            ValueError: If processing fails at any step.
        """
        try:
            logger.info(f"[{document_id}] Starting document processing: {filename}")

            # Step 1: Load document
            docs = self.loader_factory.load_document(file_path)
            logger.info(f"[{document_id}] Loaded {len(docs)} pages")

            # Step 2: Split documents
            _, ext = os.path.splitext(file_path)
            splitter = self.splitter_factory.get_splitter_for_file_type(ext)
            split_docs = splitter.split_documents(docs)
            logger.info(f"[{document_id}] Split into {len(split_docs)} chunks")

            # Step 3: Enrich metadata
            enriched_docs = self._enrich_document_metadata(
                split_docs,
                document_id=document_id,
                filename=filename,
                user_id=user_id,
                file_size=file_size,
                additional_metadata=additional_metadata,
            )
            logger.info(f"[{document_id}] Enriched metadata for {len(enriched_docs)} chunks")

            logger.info(f"[{document_id}] ✓ Document processing complete")
            return enriched_docs

        except Exception as e:
            logger.error(f"[{document_id}] ✗ Document processing failed: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to process document: {str(e)}")

    def _enrich_document_metadata(
        self,
        documents: List[Document],
        document_id: str,
        filename: str,
        user_id: Optional[str] = None,
        file_size: Optional[int] = None,
        additional_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        Enrich documents with custom metadata.

        Adds:
        - document_id: Parent document UUID
        - filename: Original filename
        - user_id: Document owner
        - file_size: Document file size
        - chunk_id: Deterministic ID (document_id:chunk:index)
        - chunk_index: 0-based chunk position
        
        Preserves loader and splitter metadata:
        - source: File path (from loader)
        - page: Page number (from PDF loader)
        - start_index: Character position in original (from splitter)

        Args:
            documents (List[Document]): Documents from splitter.
            document_id (str): Parent document UUID.
            filename (str): Original filename.
            user_id (Optional[str]): Document owner ID.
            file_size (Optional[int]): File size in bytes.
            additional_metadata (Optional[Dict[str, Any]]): Extra metadata.

        Returns:
            List[Document]: Documents with enriched metadata.
        """
        base_metadata = {
            "document_id": document_id,
            "filename": filename,
            "user_id": user_id,
        }

        if file_size is not None:
            base_metadata["file_size"] = file_size

        if additional_metadata:
            base_metadata.update(additional_metadata)

        for chunk_index, doc in enumerate(documents):
            # Preserve existing metadata (source, page, start_index from loaders/splitters)
            # Add custom metadata
            doc.metadata.update(base_metadata)
            doc.metadata["chunk_index"] = chunk_index

            # Deterministic chunk_id: document_id:chunk:index
            # Can optionally include page: document_id:page:N:chunk:index
            if "page" in doc.metadata:
                page = doc.metadata["page"]
                doc.metadata["chunk_id"] = f"{document_id}:page:{page}:chunk:{chunk_index}"
            else:
                doc.metadata["chunk_id"] = f"{document_id}:chunk:{chunk_index}"

        return documents


# Global processor instance
_processor_instance = None


def get_document_processor() -> DocumentProcessor:
    """
    Get or create the global document processor instance.

    Returns:
        DocumentProcessor: Singleton processor instance.
    """
    global _processor_instance
    if _processor_instance is None:
        _processor_instance = DocumentProcessor()
        logger.info("Initialized DocumentProcessor")
    return _processor_instance
