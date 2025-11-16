import argparse
import sys
from cli.src.commands import chat, delete, list, upload

def main():
    parser = argparse.ArgumentParser(description="DocuChat CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Start a chat session or send a single message")
    chat_parser.add_argument("message", nargs="*", help="Your message to the chat (optional, for single message mode)")
    chat_parser.add_argument("--interactive", "-i", action="store_true", help="Start an interactive chat session")

    # Upload command
    upload_parser = subparsers.add_parser("upload", help="Upload a document")
    upload_parser.add_argument("file_path", help="Path to the file to upload")

    # List command
    list_parser = subparsers.add_parser("ls", help="List uploaded documents")

    # Delete command
    delete_parser = subparsers.add_parser("rm", help="Delete a document")
    delete_parser.add_argument("document_id", help="ID of the document to delete")

    args = parser.parse_args()

    if args.command == "chat":
        chat.run_chat_command(args)
    elif args.command == "upload":
        upload.run_upload_command(args)
    elif args.command == "ls":
        list.run_list_command(args)
    elif args.command == "rm":
        delete.run_delete_command(args)
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()