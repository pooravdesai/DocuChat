from fastapi import FastAPI
from app.api import chat, documents

app = FastAPI()

app.include_router(chat.router, prefix="/chat", tags=["chat"])
app.include_router(documents.router, prefix="/documents", tags=["documents"])

@app.get("/")
def read_root():
    return {"message": "Welcome to the DocuChat API!"}