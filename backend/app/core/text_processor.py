import re
import logging
from typing import List
import fitz  # PyMuPDF
from langchain.embeddings.base import Embeddings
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
