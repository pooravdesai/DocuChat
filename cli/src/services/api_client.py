from typing import Any, Dict, List
import requests
from cli.src.config.config import cliSettings

class APIClient:
    def __init__(self):
        self.base_url = cliSettings.API_BASE_URL

    def send_chat_message(self, message: str) -> Dict[str, Any]:
        url = f"{self.base_url}/api/chat"
        payload = {"message": message}
        response = requests.post(url, json=payload)
        response.raise_for_status()  # Raise an exception for HTTP errors
        return response.json()

    def upload_document(self, file_path: str) -> Dict[str, Any]:
        url = f"{self.base_url}/api/documents"
        with open(file_path, 'rb') as file:
            files = {'file': file}
            response = requests.post(url, files=files)
        response.raise_for_status()
        return response.json()

    def list_documents(self) -> List[Dict[str, Any]]:
        url = f"{self.base_url}/api/documents"
        response = requests.get(url)
        response.raise_for_status()
        return response.json()

    def delete_document(self, document_id: str) -> Dict[str, Any]:
        url = f"{self.base_url}/api/documents/{document_id}"
        response = requests.delete(url)
        response.raise_for_status()
        return response.json()