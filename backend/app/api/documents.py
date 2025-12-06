from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, BackgroundTasks
from typing import List
from app.core.document_service import DocumentService
from app.dependencies import get_document_service
from app.models.schemas import DocumentMetadata

router = APIRouter()


@router.post("/upload", response_model=DocumentMetadata)
async def upload_document(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    document_service: DocumentService = Depends(get_document_service)
):
    """
    Upload a document.
    
    The document is validated, stored, and queued for vectorization.
    Returns immediately with document metadata and status "created".
    Vectorization happens asynchronously in the background.
    """
    try:
        metadata = await document_service.upload_document(file, background_tasks)
        return metadata
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload document: {str(e)}")


@router.get("/", response_model=List[DocumentMetadata])
async def list_documents(
    document_service: DocumentService = Depends(get_document_service)
):
    """
    List all documents.
    
    Returns metadata for all documents including their current processing status.
    """
    try:
        documents = await document_service.get_all_documents()
        return documents
    except Exception as e:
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
    try:
        document = await document_service.get_document(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        return document
    except HTTPException:
        raise
    except Exception as e:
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
    try:
        success = await document_service.delete_document(document_id)
        if not success:
            raise HTTPException(status_code=404, detail="Document not found or deletion failed")
        return {"message": "Document deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")