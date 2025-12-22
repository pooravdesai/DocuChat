"""
Text Splitter Factory
Provides a pluggable architecture for different text splitting strategies.
Defaults to RecursiveCharacterTextSplitter, configurable per document type.
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Optional
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config.config import backend_settings

logger = logging.getLogger(__name__)


class TextSplitter(ABC):
    """
    Abstract base class for text splitters.
    Implementations split documents while preserving and enhancing metadata.
    """

    @abstractmethod
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks.

        Args:
            documents (List[Document]): LangChain Document objects from loader.

        Returns:
            List[Document]: Split documents with enhanced metadata.

        Raises:
            ValueError: If splitting fails.
        """
        pass


class RecursiveCharacterTextSplitterWrapper(TextSplitter):
    """
    Wraps LangChain's RecursiveCharacterTextSplitter.
    
    Splits documents recursively using natural boundaries:
    - Double newlines (paragraphs)
    - Single newlines
    - Spaces
    - Character-by-character (fallback)
    
    Preserves and enriches metadata with:
    - start_index: Character position in original document
    - Original metadata from loader (source, page)
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        """
        Initialize the splitter.

        Args:
            chunk_size (int): Characters per chunk. Defaults to config CHUNK_SIZE.
            chunk_overlap (int): Character overlap between chunks. Defaults to config CHUNK_OVERLAP.
        """
        self.chunk_size = chunk_size or backend_settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or backend_settings.CHUNK_OVERLAP

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            add_start_index=True,  # Automatically adds "start_index" to metadata
            keep_separator=True,
            strip_whitespace=True,
        )

        logger.debug(
            f"Initialized RecursiveCharacterTextSplitter "
            f"(chunk_size={self.chunk_size}, overlap={self.chunk_overlap})"
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents using RecursiveCharacterTextSplitter.

        Args:
            documents (List[Document]): Documents from loader with page metadata.

        Returns:
            List[Document]: Split documents with start_index added to metadata.

        Raises:
            ValueError: If splitting fails.
        """
        if not documents:
            logger.debug("No documents provided for splitting")
            return []

        try:
            logger.debug(f"Splitting {len(documents)} documents")
            split_docs = self.splitter.split_documents(documents)
            logger.info(
                f"Split {len(documents)} documents into {len(split_docs)} chunks "
                f"(size={self.chunk_size}, overlap={self.chunk_overlap})"
            )
            return split_docs

        except Exception as e:
            logger.error(f"Failed to split documents: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to split documents: {str(e)}")


class TextSplitterFactory:
    """
    Factory for selecting and creating appropriate text splitters.
    Defaults to RecursiveCharacterTextSplitter for all file types.
    Configurable per document type via config.
    """

    # Registry of available splitters
    _splitters: dict = {
        "recursive": RecursiveCharacterTextSplitterWrapper,
    }

    def __init__(self):
        """Initialize the factory."""
        logger.debug("Initialized TextSplitterFactory")

    @classmethod
    def register_splitter(cls, key: str, splitter_class) -> None:
        """
        Register a new text splitter.

        Args:
            key (str): Unique key for the splitter (e.g., "token", "semantic").
            splitter_class: Splitter class inheriting from TextSplitter.

        Example:
            factory = TextSplitterFactory()
            factory.register_splitter("token", TokenTextSplitterWrapper)
            # Now "token" splitter available for use
        """
        cls._splitters[key] = splitter_class
        logger.info(f"Registered text splitter: {key} -> {splitter_class.__name__}")

    def get_splitter(
        self,
        splitter_type: str = None,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ) -> TextSplitter:
        """
        Get a text splitter by type.

        Args:
            splitter_type (str): Splitter type key. Defaults to "recursive".
            chunk_size (int): Characters per chunk. Defaults to config.
            chunk_overlap (int): Character overlap. Defaults to config.

        Returns:
            TextSplitter: Configured splitter instance.

        Raises:
            ValueError: If splitter type not found.
        """
        if splitter_type is None:
            splitter_type = getattr(backend_settings, "TEXT_SPLITTER_TYPE", "recursive").lower()

        if splitter_type not in self._splitters:
            supported = ", ".join(self._splitters.keys())
            raise ValueError(
                f"Splitter type '{splitter_type}' not supported. Supported: {supported}"
            )

        splitter_class = self._splitters[splitter_type]
        logger.debug(f"Creating splitter of type '{splitter_type}'")

        return splitter_class(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def get_splitter_for_file_type(
        self,
        file_extension: str,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ) -> TextSplitter:
        """
        Get a splitter based on file extension and config.

        Args:
            file_extension (str): File extension (e.g., ".pdf", ".txt").
            chunk_size (int): Characters per chunk.
            chunk_overlap (int): Character overlap.

        Returns:
            TextSplitter: Configured splitter instance.
        """
        # Check if there's a per-file-type splitter config
        # Format: TEXT_SPLITTER_TYPE_PDF, TEXT_SPLITTER_TYPE_TXT, etc.
        config_key = f"TEXT_SPLITTER_TYPE_{file_extension.lstrip('.').upper()}"
        splitter_type = getattr(backend_settings, config_key, None)

        if splitter_type is None:
            # Fall back to default splitter type
            splitter_type = getattr(backend_settings, "TEXT_SPLITTER_TYPE", "recursive").lower()

        logger.debug(
            f"Selected splitter '{splitter_type}' for file type '{file_extension}'"
        )

        return self.get_splitter(
            splitter_type=splitter_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def list_available_splitters(self) -> List[str]:
        """
        List all available splitter types.

        Returns:
            List[str]: Splitter type keys.
        """
        return list(self._splitters.keys())


# Global factory instance
_factory_instance: Optional[TextSplitterFactory] = None


def get_text_splitter_factory() -> TextSplitterFactory:
    """
    Get or create the global text splitter factory instance.

    Returns:
        TextSplitterFactory: Singleton factory instance.
    """
    global _factory_instance
    if _factory_instance is None:
        _factory_instance = TextSplitterFactory()
        logger.info("Initialized TextSplitterFactory")
    return _factory_instance
