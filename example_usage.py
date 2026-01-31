"""Example usage of the RAG agent."""
from agent import get_agent

# Initialize agent
agent = get_agent()

# Add some documents to the knowledge base
documents = [
    "Python is a high-level, interpreted programming language known for its simplicity.",
    "FastAPI is a modern web framework for building APIs with Python based on standard Python type hints.",
    "LangGraph is a library for building stateful, multi-actor applications with LLMs.",
    "RAG (Retrieval-Augmented Generation) combines information retrieval with language generation."
]

print("Adding documents to knowledge base...")
agent.add_documents(documents)
print(f"Added {len(documents)} documents\n")

# Chat with the agent
session_id = "example_session"

queries = [
    "What is Python?",
    "Tell me about FastAPI",
    "What is RAG?"
]

for query in queries:
    print(f"User: {query}")
    response = agent.invoke(query, session_id=session_id)
    print(f"Agent: {response}\n")

