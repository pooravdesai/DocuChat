"""
Celery application factory and configuration.
This module initializes the Celery app with settings from BackendSettings.
"""

from celery import Celery
from app.config.config import backend_settings


# Initialize Celery app
celery_app = Celery(app_name=backend_settings.PROJECT_NAME)

# Parse comma-separated CELERY_ACCEPT_CONTENT
accept_content = [c.strip() for c in backend_settings.CELERY_ACCEPT_CONTENT.split(",")]

# Configure from settings
celery_app.conf.update(
    broker_url=backend_settings.CELERY_BROKER_URL,
    result_backend=backend_settings.CELERY_RESULT_BACKEND,
    task_serializer=backend_settings.CELERY_TASK_SERIALIZER,
    result_serializer=backend_settings.CELERY_RESULT_SERIALIZER,
    accept_content=accept_content,
    task_time_limit=backend_settings.CELERY_TASK_TIME_LIMIT,
    task_soft_time_limit=backend_settings.CELERY_TASK_SOFT_TIME_LIMIT,
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    result_extended=True,
)

# Auto-discover tasks from registered modules
celery_app.autodiscover_tasks(["app.workers.tasks"])
