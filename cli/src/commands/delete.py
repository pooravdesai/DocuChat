from cli.src.services.api_client import APIClient

api_client = APIClient()

def run_delete_command(args):
    try:
        response = api_client.delete_document(args.document_id)
        print(f"Document '{args.document_id}' deleted successfully: {response.get("message", "")}")
    except Exception as e:
        print(f"Error deleting document: {e}")