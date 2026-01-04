from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging
from app.api import router as api_router
from app.config.config import backend_settings
from app.logging.config import configure_logging
from app.core.rag_engine import RAGEngine
from app.database.connection import get_database_factory
from app.auth.middleware import AuthMiddleware

# Configure logging at module load time
configure_logging(backend_settings.LOG_LEVEL)
logger = logging.getLogger(__name__)

def create_app() -> FastAPI:
    """
    Application factory to create and configure the FastAPI app.
    """
    app = FastAPI(
        title=backend_settings.PROJECT_NAME, 
        version=backend_settings.PROJECT_VERSION
    )

    # Configure CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=backend_settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Add authentication middleware for optional token extraction logging
    app.add_middleware(AuthMiddleware)

    # Get the database factory instance
    db_factory = get_database_factory()

    @app.on_event("startup")
    def startup_event():
        """
        Startup event handler.
        Initializes database connections and core services.
        """
        logger.info(f"Starting {backend_settings.PROJECT_NAME} v{backend_settings.PROJECT_VERSION}")
        db_factory.connect_to_databases()
        logger.info("Database connections established")
        app.state.rag_engine = RAGEngine()
        logger.info("Application startup complete")

    @app.on_event("shutdown")
    def shutdown_event():
        """
        Shutdown event handler.
        Closes database connections and cleans up resources.
        """
        logger.info("Shutting down application")
        db_factory.close_database_connections()
        logger.info("Application shutdown complete")

    # Register all API routes
    app.include_router(api_router, prefix="/api")

    @app.get("/", tags=["Health Check"])
    def read_root():
        return {"status": "ok"}
        
    return app

app = create_app()
