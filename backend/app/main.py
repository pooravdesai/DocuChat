from fastapi import FastAPI
from app.api import router as api_router
from app.config.config import backend_settings
from app.core.rag_engine import RAGEngine

def create_app() -> FastAPI:
    """
    Application factory to create and configure the FastAPI app.
    """
    app = FastAPI(
        title=backend_settings.PROJECT_NAME, 
        version=backend_settings.PROJECT_VERSION
    )

    @app.on_event("startup")
    def startup_event():
        app.state.rag_engine = RAGEngine()

    app.include_router(api_router, prefix="/api")

    @app.get("/", tags=["Health Check"])
    def read_root():
        return {"status": "ok"}
        
    return app

app = create_app()
