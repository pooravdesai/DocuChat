import os
from cli.services.api_client import APIClient

API_BASE_URL = "http://localhost:8000"  # Replace with your actual backend URL
api_client = APIClient(base_url=API_BASE_URL)

def run_upload_command(args):
    file_path = args.file_path
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    try:
        response = api_client.upload_document(file_path)
        print(f"File '{os.path.basename(file_path)}' uploaded successfully. Document ID: {response.get("id")}")
    except Exception as e:
        print(f"Error uploading file: {e}")