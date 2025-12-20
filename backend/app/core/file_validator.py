from fastapi import UploadFile
from typing import Tuple
from app.config.config import backend_settings


class FileValidator:
    """
    Validates uploaded files for type, size, and other constraints.
    """

    @staticmethod
    async def validate_file_type(file: UploadFile) -> Tuple[bool, str]:
        """
        Validate that the file type is allowed.

        Args:
            file (UploadFile): The uploaded file.

        Returns:
            Tuple[bool, str]: (is_valid, error_message)
        """
        allowed_types = [t.strip() for t in backend_settings.ALLOWED_FILE_TYPES.split(",")]
        if file.content_type not in allowed_types:
            return False, f"File type '{file.content_type}' is not allowed. Allowed types: {allowed_types}"
        return True, ""

    @staticmethod
    async def validate_file_size(file: UploadFile) -> Tuple[bool, str]:
        """
        Validate that the file size is within limits.

        Args:
            file (UploadFile): The uploaded file.

        Returns:
            Tuple[bool, str]: (is_valid, error_message)
        """
        # Read the file size from the uploaded file
        file_content = await file.read()
        file_size_mb = len(file_content) / (1024 * 1024)
        
        # Reset the file pointer for later reading
        await file.seek(0)
        
        if file_size_mb > backend_settings.MAX_FILE_SIZE_MB:
            return False, f"File size {file_size_mb:.2f}MB exceeds maximum allowed size of {backend_settings.MAX_FILE_SIZE_MB}MB"
        
        return True, ""

    @staticmethod
    async def validate(file: UploadFile) -> Tuple[bool, str]:
        """
        Perform comprehensive file validation.

        Args:
            file (UploadFile): The uploaded file.

        Returns:
            Tuple[bool, str]: (is_valid, error_message)
        """
        # Validate file type
        is_valid, error_msg = await FileValidator.validate_file_type(file)
        if not is_valid:
            return is_valid, error_msg
        
        # Validate file size
        is_valid, error_msg = await FileValidator.validate_file_size(file)
        if not is_valid:
            return is_valid, error_msg
        
        return True, ""
