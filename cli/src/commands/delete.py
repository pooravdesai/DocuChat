from cli.services.api_client import APIClient

API_BASE_URL = "http://localhost:8000"  # Replace with your actual backend URL
api_client = APIClient(base_url=API_BASE_URL)

def run_delete_command(args):
    try:
        response = api_client.delete_document(args.document_id)
        print(f"Document '{args.document_id}' deleted successfully: {response.get("message", "")}")
    except Exception as e:
        print(f"Error deleting document: {e}")