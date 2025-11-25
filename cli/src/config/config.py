from pydantic_settings import BaseSettings, SettingsConfigDict

class CliSettings(BaseSettings):
    """
    Represents the cli settings.
    """
    
    # Backend settings
    API_BASE_URL: str = "http://localhost:8000"
    
    # This tells Pydantic to load variables from a .env file
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

# Create a single, reusable instance of the settings
cliSettings = CliSettings()
