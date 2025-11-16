# DocuChat

DocuChat is a chat application that allows users to upload documents and interact with them using a Retrieval-Augmented Generation (RAG) engine. The application consists of a FastAPI backend and a command-line interface (CLI) for user interactions.

## Features

- Chat functionality with real-time messaging.
- Document upload and management.
- RAG engine for processing and generating responses based on uploaded documents.
- CLI for easy access to chat and document features.

## Directory Structure

```
docuchat-project
├── backend
│   ├── app
│   │   ├── api
│   │   ├── core
│   │   ├── models
│   │   └── main.py
│   └── requirements.txt
├── cli
│   ├── src
│   │   ├── commands
│   │   └── services
│   └── requirements.txt
├── .env.example
└── README.md
```

## Installation

1. Clone the repository:
   ```
   git clone <repository-url>
   cd docuchat-project
   ```

2. Set up the backend:
   - Navigate to the `backend` directory.
   - Install the required dependencies:
     ```
     pip install -r requirements.txt
     ```

3. Set up the CLI:
   - Navigate to the `cli` directory.
   - Install the required dependencies:
     ```
     pip install -r requirements.txt
     ```

4. Configure environment variables:
   - Copy `.env.example` to `.env` and update the values as needed.

## Usage

### Running the Backend

To start the FastAPI backend, run the following command from the `backend` directory:

```
uvicorn app.main:app --reload
```

### Using the CLI

To use the CLI, run the following command from the `cli/src` directory:

```
python -m __main__ [command]
```

Replace `[command]` with the desired command (e.g., `chat`).

## Contributing

Contributions are welcome! Please submit a pull request or open an issue for any enhancements or bug fixes.

## License

This project is licensed under the MIT License. See the LICENSE file for more details.