from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
from app.core.services import upload_document, get_document

router = APIRouter()

@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        document_id = await upload_document(file)
        return {"document_id": document_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/")
async def list_documents():
    try:
        documents = await get_document()
        return {"documents": documents}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))