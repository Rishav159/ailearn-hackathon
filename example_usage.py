"""Example usage of the RAG agent."""
from agent import get_agent
import json

# Initialize agent
agent = get_agent()

# Example event to classify
example_event = {
    "title": "Company All-Hands Meeting",
    "description": "Quarterly all-hands meeting scheduled for next Friday",
    "source": "Internal",
    "label": "Meeting"
}

# Example user ID
user_id = "example_user"
session_id = "example_session"

print("Classifying event for user...")
print(f"Event: {json.dumps(example_event, indent=2)}")
print(f"User ID: {user_id}\n")

response = agent.invoke(example_event, user_id, session_id=session_id)
print(f"Agent Response: {response}\n")

