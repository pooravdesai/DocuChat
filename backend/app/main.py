from fastapi import FastAPI
from app.api import router as api_router
from app.config.config import backend_settings
from app.core.rag_engine import RAGEngine
from app.database.connection import get_database_factory

def create_app() -> FastAPI:
    """
    Application factory to create and configure the FastAPI app.
    """
    app = FastAPI(
        title=backend_settings.PROJECT_NAME, 
        version=backend_settings.PROJECT_VERSION
    )

    # Get the database factory instance
    db_factory = get_database_factory()

    @app.on_event("startup")
    def startup_event():
        """
        Startup event handler.
        Initializes database connections and core services.
        """
        db_factory.connect_to_databases()
        app.state.rag_engine = RAGEngine()

    @app.on_event("shutdown")
    def shutdown_event():
        """
        Shutdown event handler.
        Closes database connections and cleans up resources.
        """
        db_factory.close_database_connections()

    app.include_router(api_router, prefix="/api")

    @app.get("/", tags=["Health Check"])
    def read_root():
        return {"status": "ok"}
        
    return app

app = create_app()
