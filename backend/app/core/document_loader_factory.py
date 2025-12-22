"""
Document Loader Factory
Provides a pluggable architecture for loading different document types.
Supports PDF, TXT, and extensible for other formats without code refactoring.
"""

import logging
from abc import ABC, abstractmethod
from typing import List, Optional
import os
from langchain.schema import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    PDFPlumberLoader,
    TextLoader,
)

logger = logging.getLogger(__name__)


class DocumentLoader(ABC):
    """
    Abstract base class for document loaders.
    Implementations load documents and return LangChain Document objects.
    """

    @abstractmethod
    def load(self, file_path: str) -> List[Document]:
        """
        Load a document from file and return as LangChain Documents.

        Args:
            file_path (str): Path to the document file.

        Returns:
            List[Document]: LangChain Document objects with page_content and metadata.

        Raises:
            ValueError: If document cannot be loaded.
        """
        pass

    @abstractmethod
    def get_supported_extensions(self) -> List[str]:
        """
        Get file extensions this loader supports (e.g., ['.pdf', '.PDF']).

        Returns:
            List[str]: Supported file extensions including dot.
        """
        pass


class PDFDocumentLoader(DocumentLoader):
    """
    Loads PDF documents using LangChain's PyMuPDFLoader.
    Fast and efficient, matches original extract_text() approach.
    """

    SUPPORTED_EXTENSIONS = [".pdf", ".PDF"]

    def load(self, file_path: str) -> List[Document]:
        """
        Load PDF document using PyMuPDFLoader.

        Args:
            file_path (str): Path to PDF file.

        Returns:
            List[Document]: Documents with page_content and metadata (source, page).

        Raises:
            ValueError: If PDF cannot be loaded.
        """
        try:
            logger.debug(f"Loading PDF with PyMuPDFLoader: {file_path}")
            loader = PyPDFLoader(file_path)
            docs = loader.load()

            if not docs:
                raise ValueError("PDF loaded but contains no pages")

            logger.info(f"Successfully loaded PDF: {len(docs)} pages from {file_path}")
            return docs

        except Exception as e:
            logger.error(f"Failed to load PDF {file_path}: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to load PDF: {str(e)}")

    def get_supported_extensions(self) -> List[str]:
        """Return supported PDF extensions."""
        return self.SUPPORTED_EXTENSIONS


class PDFPlumberDocumentLoader(DocumentLoader):
    """
    Loads PDF documents using LangChain's PDFPlumberLoader.
    Better for PDFs with tables, columns, and complex formatting.
    Slightly slower than PyMuPDF but more accurate layout preservation.
    """

    SUPPORTED_EXTENSIONS = [".pdf", ".PDF"]

    def load(self, file_path: str) -> List[Document]:
        """
        Load PDF document using PDFPlumberLoader.

        Args:
            file_path (str): Path to PDF file.

        Returns:
            List[Document]: Documents with page_content and metadata (source, page).

        Raises:
            ValueError: If PDF cannot be loaded.
        """
        try:
            logger.debug(f"Loading PDF with PDFPlumberLoader: {file_path}")
            loader = PDFPlumberLoader(file_path)
            docs = loader.load()

            if not docs:
                raise ValueError("PDF loaded but contains no pages")

            logger.info(f"Successfully loaded PDF: {len(docs)} pages from {file_path}")
            return docs

        except Exception as e:
            logger.error(f"Failed to load PDF with PDFPlumber {file_path}: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to load PDF: {str(e)}")

    def get_supported_extensions(self) -> List[str]:
        """Return supported PDF extensions."""
        return self.SUPPORTED_EXTENSIONS


class TextDocumentLoader(DocumentLoader):
    """
    Loads plain text documents using LangChain's TextLoader.
    Treats entire file as single document.
    """

    SUPPORTED_EXTENSIONS = [".txt", ".TXT", ".text", ".TEXT"]

    def load(self, file_path: str) -> List[Document]:
        """
        Load text document.

        Args:
            file_path (str): Path to text file.

        Returns:
            List[Document]: Single Document with entire file content.

        Raises:
            ValueError: If file cannot be loaded.
        """
        try:
            logger.debug(f"Loading text file: {file_path}")
            loader = TextLoader(file_path, encoding="utf-8")
            docs = loader.load()

            if not docs:
                raise ValueError("Text file loaded but is empty")

            logger.info(f"Successfully loaded text file: {file_path}")
            return docs

        except Exception as e:
            logger.error(f"Failed to load text file {file_path}: {str(e)}", exc_info=True)
            raise ValueError(f"Failed to load text file: {str(e)}")

    def get_supported_extensions(self) -> List[str]:
        """Return supported text extensions."""
        return self.SUPPORTED_EXTENSIONS


class DocumentLoaderFactory:
    """
    Factory for selecting and creating appropriate document loaders.
    Automatically discovers loaders and routes by file extension.
    """

    # Registry of available loaders
    _loaders: dict = {
        "pdf": PDFDocumentLoader(),
        "pdfplumber": PDFPlumberDocumentLoader(),
        "txt": TextDocumentLoader(),
    }

    # Mapping of file extensions to loader keys
    _extension_map: dict = {}

    def __init__(self):
        """Initialize the factory and build extension map."""
        self._build_extension_map()

    @classmethod
    def register_loader(cls, key: str, loader: DocumentLoader) -> None:
        """
        Register a new document loader.
        Use this to add support for new file types without modifying core code.

        Args:
            key (str): Unique key for the loader (e.g., "docx", "markdown", "html").
            loader (DocumentLoader): Instance of a DocumentLoader subclass.

        Example:
            factory = DocumentLoaderFactory()
            factory.register_loader("docx", DocxDocumentLoader())
            # Now supports .docx files automatically
        """
        cls._loaders[key] = loader
        logger.info(f"Registered document loader: {key} -> {loader.__class__.__name__}")
        # Rebuild extension map when new loader registered
        factory = cls()
        factory._build_extension_map()

    def _build_extension_map(self) -> None:
        """Build mapping of file extensions to loader keys."""
        self._extension_map.clear()
        for key, loader in self._loaders.items():
            for ext in loader.get_supported_extensions():
                self._extension_map[ext] = key
        logger.debug(f"Extension map built: {self._extension_map}")

    def get_loader_for_file(self, file_path: str) -> DocumentLoader:
        """
        Get appropriate loader for a file based on extension.

        Args:
            file_path (str): Path to document file.

        Returns:
            DocumentLoader: Appropriate loader instance.

        Raises:
            ValueError: If file type is not supported.
        """
        _, ext = os.path.splitext(file_path)

        if ext not in self._extension_map:
            supported = ", ".join(self._extension_map.keys())
            raise ValueError(
                f"File type '{ext}' not supported. Supported: {supported}"
            )

        loader_key = self._extension_map[ext]
        loader = self._loaders[loader_key]

        logger.debug(f"Selected loader '{loader_key}' for file {file_path}")
        return loader

    def get_loader_by_key(self, key: str) -> Optional[DocumentLoader]:
        """
        Get a loader by its registration key.

        Args:
            key (str): Loader key (e.g., "pdf", "pdfplumber", "txt").

        Returns:
            Optional[DocumentLoader]: Loader instance or None if not found.
        """
        return self._loaders.get(key)

    def list_supported_formats(self) -> dict:
        """
        List all supported file formats and their extensions.

        Returns:
            dict: Mapping of loader keys to supported extensions.

        Example:
            {
                "pdf": [".pdf", ".PDF"],
                "txt": [".txt", ".TXT", ".text"],
                "pdfplumber": [".pdf", ".PDF"]
            }
        """
        formats = {}
        for key, loader in self._loaders.items():
            formats[key] = loader.get_supported_extensions()
        return formats

    def load_document(self, file_path: str) -> List[Document]:
        """
        Load a document from file using appropriate loader.

        Args:
            file_path (str): Path to document file.

        Returns:
            List[Document]: LangChain Document objects.

        Raises:
            ValueError: If file type not supported or loading fails.
        """
        loader = self.get_loader_for_file(file_path)
        return loader.load(file_path)


# Global factory instance
_factory_instance: Optional[DocumentLoaderFactory] = None


def get_document_loader_factory() -> DocumentLoaderFactory:
    """
    Get or create the global document loader factory instance.

    Returns:
        DocumentLoaderFactory: Singleton factory instance.
    """
    global _factory_instance
    if _factory_instance is None:
        _factory_instance = DocumentLoaderFactory()
        logger.info("Initialized DocumentLoaderFactory")
    return _factory_instance
