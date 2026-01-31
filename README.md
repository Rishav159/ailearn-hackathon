# RAG Agent Boilerplate

A simple, extensible RAG (Retrieval-Augmented Generation) agent built with FastAPI, LangGraph, and LangChain. This boilerplate provides a clean foundation for building RAG applications with chat persistence and LLM abstraction.

## Features

- **Simple RAG Agent**: Single generic agent using LangGraph for orchestration
- **LLM Abstraction**: Extensible design to integrate with any LLM provider
- **Chat Persistence**: SQLite-based chat history storage
- **FastAPI Endpoints**: RESTful API for agent interaction
- **Vector Store**: ChromaDB-based vector storage with embeddings
- **Standard Practices**: Clean architecture, type hints, error handling

## Project Structure

```
.
├── api.py                 # FastAPI endpoints
├── agent.py               # LangGraph RAG agent
├── chat_persistence.py    # Chat history persistence layer
├── config.py              # Configuration management
├── llm_providers.py       # LLM provider abstraction
├── main.py                # Application entry point
├── vector_store.py        # Vector store management
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variables template
└── README.md              # This file
```

## Installation

1. **Clone the repository** (if applicable) or navigate to the project directory

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   
   **Note**: If you encounter dependency conflicts, try:
   ```bash
   # Option 1: Let pip resolve compatible versions
   pip install --upgrade pip setuptools wheel
   pip install -r requirements.txt
   
   # Option 2: Install core packages first
   pip install langchain-core langchain langchain-community langchain-openai langgraph
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   ```bash
   cp .env.example .env
   # Edit .env and add your API keys
   ```

## Configuration

Create a `.env` file based on `.env.example`:

```env
# LLM Configuration
LLM_PROVIDER=openai
LLM_MODEL=gpt-3.5-turbo
OPENAI_API_KEY=your_openai_api_key_here

# Vector Store Configuration
VECTOR_STORE_PATH=./vector_store
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Database Configuration
DATABASE_URL=sqlite:///./chat_history.db

# Server Configuration
HOST=0.0.0.0
PORT=8000
```

## Quick Start

### Step 1: Install Dependencies

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install packages
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2: Configure Environment

Create a `.env` file in the project root:

```bash
# Copy the example (if .env.example exists) or create manually
cat > .env << EOF
LLM_PROVIDER=openai
LLM_MODEL=gpt-3.5-turbo
OPENAI_API_KEY=your_openai_api_key_here
VECTOR_STORE_PATH=./vector_store
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
DATABASE_URL=sqlite:///./chat_history.db
HOST=0.0.0.0
PORT=8000
EOF
```

**Important**: Replace `your_openai_api_key_here` with your actual OpenAI API key.

### Step 3: Run the Server

```bash
python main.py
```

The server will start at `http://localhost:8000`

### Step 4: Access the API

- **Interactive API Docs**: Open `http://localhost:8000/docs` in your browser
- **Alternative Docs**: `http://localhost:8000/redoc`
- **Health Check**: `http://localhost:8000/health`

## Usage

### Starting the Server

**Method 1: Using main.py (Recommended)**
```bash
python main.py
```

**Method 2: Using uvicorn directly**
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`

### API Documentation

Once the server is running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Managing the Vector Store

**Method 1: Using the Utils Script (Recommended)**

The `seeder/utils.py` script provides a CLI interface for managing the vector store:

```bash
# Add documents
python seeder/utils.py add seeder/example_documents.json

# Get vector store information
python seeder/utils.py info

# Delete specific documents
python seeder/utils.py delete --ids doc1 doc2

# Reset the entire vector store
python seeder/utils.py reset
```

See `seeder/README.md` for detailed documentation on all available commands.

**Method 2: Using curl**

```bash
curl -X POST "http://localhost:8000/documents" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Python is a high-level programming language.",
      "FastAPI is a modern web framework for building APIs."
    ],
    "metadatas": [
      {"source": "python_docs"},
      {"source": "fastapi_docs"}
    ]
  }'
```

**Method 3: Using Python Script**

```python
import requests

response = requests.post(
    "http://localhost:8000/documents",
    json={
        "texts": ["Your document text here..."],
        "metadatas": [{"source": "example.txt"}]
    }
)
print(response.json())
```

For more details on the seeder script, see `seeder/README.md`.

### Chatting with the Agent

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is Python?",
    "session_id": "user_123"
  }'
```

### Getting Chat History

```bash
curl "http://localhost:8000/chat/history/user_123"
```

### Listing All Sessions

```bash
curl "http://localhost:8000/sessions"
```

### Deleting a Session

```bash
curl -X DELETE "http://localhost:8000/chat/history/user_123"
```

## Extending the LLM Provider

To add a new LLM provider:

1. **Create a new provider class** in `llm_providers.py`:

```python
class AnthropicProvider(LLMProvider):
    """Anthropic LLM provider implementation."""
    
    def __init__(self, model: str = "claude-3-sonnet", api_key: str = None):
        # Implementation
        pass
    
    def get_chat_model(self) -> BaseChatModel:
        # Return LangChain chat model
        pass
    
    def invoke(self, messages: List[BaseMessage]) -> str:
        # Invoke and return response
        pass
```

2. **Update the factory function**:

```python
def get_llm_provider(provider_name: Optional[str] = None) -> LLMProvider:
    provider = provider_name or settings.llm_provider.lower()
    
    if provider == "openai":
        return OpenAIProvider()
    elif provider == "anthropic":
        return AnthropicProvider()
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
```

3. **Update configuration** to use the new provider

## Architecture

### Agent Flow

1. **User Query** → Received via API
2. **Retrieve Context** → Vector store similarity search
3. **Generate Response** → LLM with context and chat history
4. **Persist** → Save messages to database

### Components

- **RAGAgent**: Main agent class using LangGraph
- **VectorStore**: Manages document embeddings and retrieval
- **ChatPersistence**: Handles chat history storage
- **LLMProvider**: Abstract interface for LLM integration

## Development

### Code Style

- Type hints throughout
- Pydantic models for validation
- Error handling with HTTPException
- Dependency injection for testability

### Testing

To test the API endpoints, you can use the interactive Swagger UI at `/docs` or tools like `curl` or `httpie`.

## License

This is a boilerplate project. Use as needed.

## Troubleshooting

### Dependency Conflicts

If you encounter dependency conflicts during installation:

1. **Upgrade pip and install tools**:
   ```bash
   pip install --upgrade pip setuptools wheel
   ```

2. **Install LangChain packages first**:
   ```bash
   pip install langchain-core langchain langchain-community langchain-openai langgraph
   pip install -r requirements.txt
   ```

3. **Use a fresh virtual environment**:
   ```bash
   python -m venv venv --clear
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Notes

- The vector store persists to disk in the `vector_store/` directory
- Chat history is stored in SQLite database (`chat_history.db`)
- The embedding model is downloaded on first use (may take time)
- For production, consider using a more robust database and vector store
- Requirements use version ranges to allow pip to resolve compatible versions

