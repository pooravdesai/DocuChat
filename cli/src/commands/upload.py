import os
from cli.src.services.api_client import APIClient

api_client = APIClient()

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