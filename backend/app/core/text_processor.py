import re
from typing import List
import fitz  # PyMuPDF
from app.config.config import backend_settings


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
                for page_num in range(len(pdf)):
                    page = pdf[page_num]
                    text += page.get_text()
        except Exception as e:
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

        return chunks

    @staticmethod
    async def get_embeddings(
        texts: List[str],
        openai_client
    ) -> List[List[float]]:
        """
        Generate embeddings for a list of texts using OpenAI API.

        Args:
            texts (List[str]): List of texts to embed.
            openai_client: OpenAI client instance.

        Returns:
            List[List[float]]: List of embedding vectors.
        """
        if not texts:
            return []

        try:
            response = openai_client.embeddings.create(
                input=texts,
                model=backend_settings.OPENAI_EMBEDDING_MODEL
            )
            
            # Extract embeddings from response
            embeddings = [item.embedding for item in response.data]
            return embeddings
        except Exception as e:
            raise ValueError(f"Failed to generate embeddings: {str(e)}")
