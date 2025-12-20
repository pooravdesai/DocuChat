from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
import logging
from typing import List
from app.core.document_service import DocumentService
from app.dependencies import get_document_service
from app.models.schemas import DocumentMetadata

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/upload", response_model=DocumentMetadata)
async def upload_document(
    file: UploadFile = File(...),
    document_service: DocumentService = Depends(get_document_service)
):
    """
    Upload a document.
    
    The document is validated, stored, and queued for vectorization.
    Returns immediately with document metadata and status "created".
    Vectorization happens asynchronously in Celery workers.
    """
    logger.info(f"POST /api/documents/upload - File: {file.filename}, Size: {file.size} bytes")
    try:
        metadata = await document_service.upload_document(file)
        logger.info(f"Document uploaded successfully: {metadata.document_id}")
        return metadata
    except ValueError as e:
        logger.error(f"Validation error during upload: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error during upload: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to upload document: {str(e)}")


@router.get("/", response_model=List[DocumentMetadata])
async def list_documents(
    document_service: DocumentService = Depends(get_document_service)
):
    """
    List all documents.
    
    Returns metadata for all documents including their current processing status.
    """
    logger.info("GET /api/documents/")
    try:
        documents = await document_service.get_all_documents()
        logger.debug(f"Retrieved {len(documents)} documents")
        return documents
    except Exception as e:
        logger.error(f"Error retrieving documents: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to retrieve documents: {str(e)}")


@router.get("/{document_id}", response_model=DocumentMetadata)
async def get_document(
    document_id: str,
    document_service: DocumentService = Depends(get_document_service)
):
    """
    Get a specific document by ID.
    
    Returns metadata and current processing status for the document.
    """
    logger.info(f"GET /api/documents/{document_id}")
    try:
        document = await document_service.get_document(document_id)
        if not document:
            logger.warning(f"Document not found: {document_id}")
            raise HTTPException(status_code=404, detail="Document not found")
        logger.debug(f"Retrieved document: {document_id}")
        return document
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving document {document_id}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to retrieve document: {str(e)}")


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    document_service: DocumentService = Depends(get_document_service)
):
    """
    Delete a document.
    
    Removes the document file, metadata, and associated vectors from the system.
    """
    logger.info(f"DELETE /api/documents/{document_id}")
    try:
        success = await document_service.delete_document(document_id)
        if not success:
            logger.warning(f"Document not found or deletion failed: {document_id}")
            raise HTTPException(status_code=404, detail="Document not found or deletion failed")
        logger.info(f"Document deleted successfully: {document_id}")
        return {"message": "Document deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document {document_id}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")