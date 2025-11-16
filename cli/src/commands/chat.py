from cli.src.services.api_client import send_chat_message

def run_chat_command(args):
    if args.interactive:
        print("Starting interactive chat (type 'exit' to quit):")
        while True:
            message = input("You: ")
            if message.lower() == 'exit':
                break
            response = send_chat_message(message)
            print("DocuChat:", response)
    elif args.message:
        message = " ".join(args.message)
        response = send_chat_message(message)
        print("DocuChat:", response)
    else:
        print("Please provide a message or use --interactive for a chat session.")