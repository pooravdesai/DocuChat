import re
import logging
from typing import List, Optional, Dict, Any
import fitz  # PyMuPDF
from langchain.embeddings.base import Embeddings
from langchain.schema import Document
from app.config.config import backend_settings

logger = logging.getLogger(__name__)


class TextProcessor:
    """
    Handles text extraction, chunking, and embedding generation.
    """

    @staticmethod
    def extract_text(file_path: str) -> str:
        """
        Extract text from a PDF file.

        Args:
            file_path (str): Path to the PDF file.

        Returns:
            str: The extracted text.
        """
        text = ""
        try:
            with fitz.open(file_path) as pdf:
                logger.debug(f"Opened PDF file: {file_path} with {len(pdf)} pages")
                for page_num in range(len(pdf)):
                    page = pdf[page_num]
                    text += page.get_text()
            logger.info(f"Successfully extracted text from {file_path}: {len(text)} characters")
        except Exception as e:
            logger.error(f"Failed to extract text from PDF {file_path}: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to extract text from PDF: {str(e)}")
        
        return text.strip()

    @staticmethod
    def chunk_text(
        text: str,
        chunk_size: int = None,
        overlap: int = None
    ) -> List[str]:
        """
        Split text into overlapping chunks.

        Args:
            text (str): The text to chunk.
            chunk_size (int): Size of each chunk in characters. Defaults to config value.
            overlap (int): Number of overlapping characters between chunks. Defaults to config value.

        Returns:
            List[str]: List of text chunks.
        """
        if chunk_size is None:
            chunk_size = backend_settings.CHUNK_SIZE
        if overlap is None:
            overlap = backend_settings.CHUNK_OVERLAP

        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        if len(text) <= chunk_size:
            logger.debug(f"Text length ({len(text)}) <= chunk_size ({chunk_size}), returning single chunk")
            return [text] if text else []

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end].strip()
            
            if chunk:  # Only add non-empty chunks
                chunks.append(chunk)

            # Move start position, accounting for overlap
            start = end - overlap if end < len(text) else len(text)

        logger.info(f"Text chunked into {len(chunks)} chunks (size={chunk_size}, overlap={overlap})")
        return chunks

    @staticmethod
    async def get_embeddings(
        texts: List[str],
        embedding_provider: Embeddings
    ) -> List[List[float]]:
        """
        Generate embeddings for a list of texts using LangChain provider.

        Args:
            texts (List[str]): List of texts to embed.
            embedding_provider (Embeddings): LangChain embeddings provider instance.

        Returns:
            List[List[float]]: List of embedding vectors.
        """
        if not texts:
            logger.debug("No texts provided for embedding generation")
            return []

        try:
            logger.info(f"Generating embeddings for {len(texts)} texts")
            embeddings = await embedding_provider.aembed_documents(texts)
            logger.info(f"Successfully generated {len(embeddings)} embeddings")
            return embeddings
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to generate embeddings: {str(e)}")

    @staticmethod
    def chunks_to_langchain_documents(
        chunks: List[str],
        document_id: str,
        filename: str,
        user_id: Optional[str] = None,
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Convert text chunks to LangChain Document objects with metadata.
        
        This enables seamless integration with LangChain's retrieval and 
        RAG chains while maintaining all document context.

        Args:
            chunks (List[str]): List of text chunks.
            document_id (str): Unique identifier of the parent document.
            filename (str): Original filename of the document.
            user_id (Optional[str]): ID of the document owner.
            additional_metadata (Optional[Dict[str, Any]]): Extra metadata to include.

        Returns:
            List[Document]: LangChain Document objects with metadata.
        """
        if not chunks:
            logger.debug("No chunks provided for document conversion")
            return []
        
        documents = []
        base_metadata = {
            "document_id": document_id,
            "filename": filename,
            "user_id": user_id,
            "source": filename  # LangChain convention
        }
        
        # Merge additional metadata if provided
        if additional_metadata:
            base_metadata.update(additional_metadata)
        
        try:
            for chunk_index, chunk_text in enumerate(chunks):
                # Create chunk-specific metadata
                chunk_metadata = base_metadata.copy()
                chunk_metadata["chunk_index"] = chunk_index
                chunk_metadata["chunk_id"] = f"{document_id}:chunk:{chunk_index}"
                
                # Create LangChain Document
                doc = Document(
                    page_content=chunk_text,
                    metadata=chunk_metadata
                )
                documents.append(doc)
            
            logger.info(
                f"Converted {len(chunks)} chunks to {len(documents)} LangChain Documents "
                f"for document {document_id}"
            )
            return documents
        except Exception as e:
            logger.error(
                f"Failed to convert chunks to Documents for {document_id}: {str(e)}",
                exc_info=True
            )
            raise ValueError(f"Failed to convert chunks to Documents: {str(e)}")

