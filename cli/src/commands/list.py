from cli.services.api_client import APIClient

API_BASE_URL = "http://localhost:8000"  # Replace with your actual backend URL
api_client = APIClient(base_url=API_BASE_URL)

def run_list_command(args):
    try:
        documents = api_client.list_documents()
        if documents:
            print("Uploaded documents:")
            for doc in documents:
                print(f"  ID: {doc.get("id")}, Name: {doc.get("filename")}")
        else:
            print("No documents uploaded yet.")
    except Exception as e:
        print(f"Error listing documents: {e}")