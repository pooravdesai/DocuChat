from typing import List, Dict, Any

class DocumentService:
    def upload_document(self, file: Any) -> Dict[str, Any]:
        pass

    def get_document(self, document_id: str) -> Dict[str, Any]:
        pass

    def list_documents(self) -> List[Dict[str, Any]]:
        pass

class ChatService:
    def send_message(self, chat_id: str, message: str) -> Dict[str, Any]:
        pass

    def receive_messages(self, chat_id: str) -> List[Dict[str, Any]]:
        pass

    def list_chats(self) -> List[Dict[str, Any]]:
        pass

class RAGService:
    def generate_response(self, query: str) -> str:
        pass

    def process_document(self, document_id: str) -> None:
        pass