import os
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional


class AbstractFileStorage(ABC):
    """
    Abstract interface for file storage strategies.
    Allows swapping between local filesystem, S3, GCS, etc.
    """

    @abstractmethod
    async def save(self, file_content: bytes, file_path: str) -> str:
        """
        Save file content to storage.

        Args:
            file_content (bytes): The file content to save.
            file_path (str): The path where the file should be saved.

        Returns:
            str: The full path or URI of the saved file.
        """
        pass

    @abstractmethod
    async def read(self, file_path: str) -> bytes:
        """
        Read file content from storage.

        Args:
            file_path (str): The path of the file to read.

        Returns:
            bytes: The file content.
        """
        pass

    @abstractmethod
    async def delete(self, file_path: str) -> bool:
        """
        Delete a file from storage.

        Args:
            file_path (str): The path of the file to delete.

        Returns:
            bool: True if deleted successfully, False otherwise.
        """
        pass

    @abstractmethod
    async def exists(self, file_path: str) -> bool:
        """
        Check if a file exists in storage.

        Args:
            file_path (str): The path of the file to check.

        Returns:
            bool: True if the file exists, False otherwise.
        """
        pass


class LocalFileStorage(AbstractFileStorage):
    """
    Concrete implementation of file storage using the local filesystem.
    """

    def __init__(self, base_path: str):
        """
        Initialize local file storage.

        Args:
            base_path (str): The base directory path for storing files.
        """
        self.base_path = Path(base_path)
        # Create the base directory if it doesn't exist
        self.base_path.mkdir(parents=True, exist_ok=True)

    async def save(self, file_content: bytes, file_path: str) -> str:
        """
        Save file to local filesystem.
        """
        full_path = self.base_path / file_path
        # Create parent directories if they don't exist
        full_path.parent.mkdir(parents=True, exist_ok=True)
        # Write the file
        with open(full_path, "wb") as f:
            f.write(file_content)
        return str(full_path)

    async def read(self, file_path: str) -> bytes:
        """
        Read file from local filesystem.
        """
        full_path = self.base_path / file_path
        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {full_path}")
        with open(full_path, "rb") as f:
            return f.read()

    async def delete(self, file_path: str) -> bool:
        """
        Delete file from local filesystem.
        """
        full_path = self.base_path / file_path
        try:
            if full_path.is_file():
                full_path.unlink()
                # Clean up empty parent directories
                try:
                    full_path.parent.rmdir()
                except OSError:
                    pass  # Directory not empty, that's fine
                return True
            return False
        except Exception:
            return False

    async def exists(self, file_path: str) -> bool:
        """
        Check if file exists in local filesystem.
        """
        full_path = self.base_path / file_path
        return full_path.is_file()
