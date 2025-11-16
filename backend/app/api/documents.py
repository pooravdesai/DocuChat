from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
from app.core.services import save_document, get_documents

router = APIRouter()

@router.post("/upload/")
async def upload_document(file: UploadFile = File(...)):
    try:
        document_id = await save_document(file)
        return {"document_id": document_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/documents/")
async def list_documents():
    try:
        documents = await get_documents()
        return {"documents": documents}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))