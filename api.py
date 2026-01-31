"""FastAPI endpoints for the RAG agent."""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from agent import get_agent, RAGAgent
from chat_persistence import get_chat_persistence
from employee_db import get_employee_persistence, Employee
from events_db import get_event_persistence, Event
from notifications_db import get_notification_persistence, Notification
from enums import NotificationImportance
import uuid
from pathlib import Path
import json
import re

app = FastAPI(
    title="RAG Agent API",
    description="Simple RAG agent with LangGraph and FastAPI",
    version="1.0.0"
)


# Request/Response Models
class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    query: str = Field(..., description="User query")
    session_id: str = Field(default="default", description="Chat session identifier")


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    response: str = Field(..., description="Agent response")
    session_id: str = Field(..., description="Chat session identifier")


class DocumentRequest(BaseModel):
    """Request model for adding documents."""
    texts: List[str] = Field(..., description="List of text documents to add")
    metadatas: Optional[List[Dict[str, str]]] = Field(
        default=None,
        description="Optional metadata for each document"
    )


class DocumentResponse(BaseModel):
    """Response model for adding documents."""
    message: str = Field(..., description="Success message")
    documents_added: int = Field(..., description="Number of documents added")


class ChatHistoryResponse(BaseModel):
    """Response model for chat history."""
    session_id: str = Field(..., description="Chat session identifier")
    messages: List[Dict[str, str]] = Field(..., description="List of messages")


class SessionListResponse(BaseModel):
    """Response model for session list."""
    sessions: List[str] = Field(..., description="List of session IDs")


class DeleteDocumentsRequest(BaseModel):
    """Request model for deleting documents."""
    ids: List[str] = Field(..., description="List of document IDs to delete")


class VectorStoreResponse(BaseModel):
    """Response model for vector store operations."""
    message: str = Field(..., description="Operation message")
    success: bool = Field(..., description="Whether the operation was successful")


class VectorStoreInfoResponse(BaseModel):
    """Response model for vector store info."""
    document_count: int = Field(..., description="Number of documents in the store")
    persist_directory: str = Field(..., description="Path to the vector store")


class CompanyEvent(BaseModel):
    """Model for a company event."""
    title: str = Field(..., description="Event title")
    description: str = Field(..., description="Event description")
    source: Optional[str] = Field(default=None, description="Event source (optional)")
    label: Optional[str] = Field(default=None, description="Event label/category (optional)")


class ClassifyRequest(BaseModel):
    """Request model for classify endpoint."""
    company_event: CompanyEvent = Field(..., description="Company event to classify")
    user_id: str = Field(..., description="User ID to classify the event for")
    session_id: Optional[str] = Field(default=None, description="Optional session ID for chat history")


class ClassifyResponse(BaseModel):
    """Response model for classify endpoint."""
    classification: str = Field(..., description="Classification result from the agent")


class EmployeeDocumentRequest(BaseModel):
    """Request model for adding employee document."""
    employee_id: str = Field(..., description="Employee ID")
    title: str = Field(..., description="Document title")
    text: str = Field(..., description="Document text content")


class EmployeeDocumentResponse(BaseModel):
    """Response model for employee document operations."""
    message: str = Field(..., description="Success message")
    document_id: Optional[str] = Field(default=None, description="Document ID if applicable")


class EmployeeDocumentsResponse(BaseModel):
    """Response model for getting employee documents."""
    employee_id: str = Field(..., description="Employee ID")
    documents: List[Dict[str, Any]] = Field(..., description="List of documents with metadata")


# Employee CRUD Models
class EmployeeCreate(BaseModel):
    """Request model for creating an employee."""
    employee_id: str = Field(..., description="Unique employee ID")
    name: str = Field(..., description="Employee name")
    role: str = Field(..., description="Employee role")
    level: str = Field(..., description="Level in the company")
    department: str = Field(..., description="Department")
    slack_user_id: Optional[str] = Field(default=None, description="Slack user ID")
    background_info: Optional[str] = Field(default=None, description="Background information")
    history_with_company: Optional[str] = Field(default=None, description="History with company")


class EmployeeUpdate(BaseModel):
    """Request model for updating an employee."""
    name: Optional[str] = Field(default=None, description="Employee name")
    role: Optional[str] = Field(default=None, description="Employee role")
    level: Optional[str] = Field(default=None, description="Level in the company")
    department: Optional[str] = Field(default=None, description="Department")
    slack_user_id: Optional[str] = Field(default=None, description="Slack user ID")
    background_info: Optional[str] = Field(default=None, description="Background information")
    history_with_company: Optional[str] = Field(default=None, description="History with company")


class EmployeeResponse(BaseModel):
    """Response model for employee data."""
    id: int = Field(..., description="Database ID")
    employee_id: str = Field(..., description="Employee ID")
    name: str = Field(..., description="Employee name")
    role: str = Field(..., description="Employee role")
    level: str = Field(..., description="Level in the company")
    department: str = Field(..., description="Department")
    slack_user_id: Optional[str] = Field(default=None, description="Slack user ID")
    background_info: Optional[str] = Field(default=None, description="Background information")
    history_with_company: Optional[str] = Field(default=None, description="History with company")
    
    @classmethod
    def from_orm(cls, employee: Employee):
        """Create response from Employee ORM object."""
        return cls(
            id=employee.id,
            employee_id=employee.employee_id,
            name=employee.name,
            role=employee.role,
            level=employee.level,
            department=employee.department,
            slack_user_id=employee.slack_user_id,
            background_info=employee.background_info,
            history_with_company=employee.history_with_company
        )


class EmployeeListResponse(BaseModel):
    """Response model for employee list."""
    employees: List[EmployeeResponse] = Field(..., description="List of employees")


# Event CRUD Models
class EventCreate(BaseModel):
    """Request model for creating an event."""
    event_title: Optional[str] = Field(default=None, description="Event title")
    event_details: str = Field(..., description="Event details")
    author: Optional[str] = Field(default=None, description="Employee ID of the author")
    label: Optional[str] = Field(default=None, description="Event label")


class EventUpdate(BaseModel):
    """Request model for updating an event."""
    event_title: Optional[str] = Field(default=None, description="Event title")
    event_details: Optional[str] = Field(default=None, description="Event details")
    author: Optional[str] = Field(default=None, description="Employee ID of the author")
    label: Optional[str] = Field(default=None, description="Event label")
    processed: Optional[bool] = Field(default=None, description="Processed flag")


class EventResponse(BaseModel):
    """Response model for event data."""
    event_id: str = Field(..., description="Event ID (UUID)")
    event_title: Optional[str] = Field(default=None, description="Event title")
    event_details: str = Field(..., description="Event details")
    author: Optional[str] = Field(default=None, description="Employee ID of the author")
    label: Optional[str] = Field(default=None, description="Event label")
    processed: bool = Field(default=False, description="Processed flag")
    
    @classmethod
    def from_orm(cls, event: Event):
        """Create response from Event ORM object."""
        return cls(
            event_id=event.event_id,
            event_title=event.event_title,
            event_details=event.event_details,
            author=event.author,
            label=event.label,
            processed=event.processed
        )


class EventListResponse(BaseModel):
    """Response model for event list."""
    events: List[EventResponse] = Field(..., description="List of events")


class NotificationCreate(BaseModel):
    """Request model for creating a notification."""
    event_id: str = Field(..., description="Event ID (FK to events)")
    user_id: str = Field(..., description="User ID (FK to employees)")
    text: str = Field(..., description="Notification text")
    processed: bool = Field(default=False, description="Processed flag")
    importance: Optional[str] = Field(default=None, description="Importance level (Important, Good to know, Not relevant, Noise)")
    classification_reason: Optional[str] = Field(default=None, description="Reasoning for the classification")


class NotificationUpdate(BaseModel):
    """Request model for updating a notification."""
    event_id: Optional[str] = Field(default=None, description="Event ID")
    user_id: Optional[str] = Field(default=None, description="User ID")
    text: Optional[str] = Field(default=None, description="Notification text")
    processed: Optional[bool] = Field(default=None, description="Processed flag")
    importance: Optional[str] = Field(default=None, description="Importance level (Important, Good to know, Not relevant, Noise)")
    classification_reason: Optional[str] = Field(default=None, description="Reasoning for the classification")


class NotificationResponse(BaseModel):
    """Response model for notification data."""
    id: str = Field(..., description="Notification ID (UUID)")
    event_id: str = Field(..., description="Event ID")
    user_id: str = Field(..., description="User ID")
    text: str = Field(..., description="Notification text")
    processed: bool = Field(default=False, description="Processed flag")
    importance: Optional[str] = Field(default=None, description="Importance level")
    classification_reason: Optional[str] = Field(default=None, description="Reasoning for the classification")
    
    @classmethod
    def from_orm(cls, notification: Notification):
        """Create response from Notification ORM object."""
        return cls(
            id=notification.id,
            event_id=notification.event_id,
            user_id=notification.user_id,
            text=notification.text,
            processed=notification.processed,
            importance=notification.importance,
            classification_reason=notification.classification_reason
        )


class NotificationListResponse(BaseModel):
    """Response model for notification list."""
    notifications: List[NotificationResponse] = Field(..., description="List of notifications")


class BatchProcessResponse(BaseModel):
    """Response model for batch processing."""
    message: str = Field(..., description="Processing message")
    events_processed: int = Field(..., description="Number of events processed")
    employees_processed: int = Field(..., description="Number of employees processed")
    notifications_created: int = Field(..., description="Number of notifications created")


# Dependency injection
def get_agent_dependency() -> RAGAgent:
    """Dependency to get agent instance."""
    return get_agent()


@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint - serves the UI."""
    return get_classify_ui()


@app.get("/ui", response_class=HTMLResponse)
async def classify_ui():
    """Serve the classify UI."""
    return get_classify_ui()


def get_classify_ui() -> str:
    """Get the HTML for the classify UI from the public folder."""
    # Get the directory where this file is located
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "index.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    agent: RAGAgent = Depends(get_agent_dependency)
):
    """
    Chat with the RAG agent.
    
    Args:
        request: Chat request with query and session_id
        agent: RAG agent instance
    
    Returns:
        Chat response with agent's answer
    """
    try:
        response = agent.invoke(request.query, request.session_id)
        return ChatResponse(
            response=response,
            session_id=request.session_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")


@app.post("/documents", response_model=DocumentResponse)
async def add_documents(
    request: DocumentRequest,
    agent: RAGAgent = Depends(get_agent_dependency)
):
    """
    Add documents to the knowledge base.
    
    Args:
        request: Document request with texts and optional metadatas
        agent: RAG agent instance
    
    Returns:
        Response with number of documents added
    """
    try:
        agent.add_documents(request.texts, request.metadatas)
        return DocumentResponse(
            message="Documents added successfully",
            documents_added=len(request.texts)
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error adding documents: {str(e)}"
        )


@app.get("/chat/history/{session_id}", response_model=ChatHistoryResponse)
async def get_chat_history(session_id: str):
    """
    Get chat history for a session.
    
    Args:
        session_id: Chat session identifier
    
    Returns:
        Chat history with all messages
    """
    try:
        chat_persistence = get_chat_persistence()
        messages = chat_persistence.get_messages(session_id)
        
        message_list = [
            {
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp.isoformat()
            }
            for msg in messages
        ]
        
        return ChatHistoryResponse(
            session_id=session_id,
            messages=message_list
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving chat history: {str(e)}"
        )


@app.get("/sessions", response_model=SessionListResponse)
async def get_sessions():
    """
    Get all chat sessions.
    
    Returns:
        List of all session IDs
    """
    try:
        chat_persistence = get_chat_persistence()
        sessions = chat_persistence.get_all_sessions()
        return SessionListResponse(sessions=sessions)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving sessions: {str(e)}"
        )


@app.delete("/chat/history/{session_id}")
async def delete_session(session_id: str):
    """
    Delete a chat session.
    
    Args:
        session_id: Chat session identifier
    
    Returns:
        Success message
    """
    try:
        chat_persistence = get_chat_persistence()
        deleted = chat_persistence.delete_session(session_id)
        if deleted:
            return {"message": f"Session {session_id} deleted successfully"}
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Session {session_id} not found"
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting session: {str(e)}"
        )


@app.delete("/documents", response_model=VectorStoreResponse)
async def delete_documents(
    request: DeleteDocumentsRequest,
    agent: RAGAgent = Depends(get_agent_dependency)
):
    """
    Delete documents from the vector store by IDs.
    
    Args:
        request: Request with list of document IDs to delete
        agent: RAG agent instance
    
    Returns:
        Response indicating success or failure
    """
    try:
        vector_store = agent.vector_store
        success = vector_store.delete_documents(request.ids)
        if success:
            return VectorStoreResponse(
                message=f"Successfully deleted {len(request.ids)} document(s)",
                success=True
            )
        else:
            raise HTTPException(
                status_code=500,
                detail="Failed to delete documents"
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting documents: {str(e)}"
        )


@app.delete("/documents/reset", response_model=VectorStoreResponse)
async def reset_vector_store(
    agent: RAGAgent = Depends(get_agent_dependency)
):
    """
    Reset the vector store by deleting all documents.
    
    Args:
        agent: RAG agent instance
    
    Returns:
        Response indicating success or failure
    """
    try:
        vector_store = agent.vector_store
        success = vector_store.reset()
        if success:
            return VectorStoreResponse(
                message="Vector store reset successfully",
                success=True
            )
        else:
            raise HTTPException(
                status_code=500,
                detail="Failed to reset vector store"
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error resetting vector store: {str(e)}"
        )


@app.get("/documents/info", response_model=VectorStoreInfoResponse)
async def get_vector_store_info(
    agent: RAGAgent = Depends(get_agent_dependency)
):
    """
    Get information about the vector store.
    
    Args:
        agent: RAG agent instance
    
    Returns:
        Vector store information
    """
    try:
        vector_store = agent.vector_store
        info = vector_store.get_collection_info()
        return VectorStoreInfoResponse(
            document_count=info["document_count"],
            persist_directory=info["persist_directory"]
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving vector store info: {str(e)}"
        )


@app.post("/classify", response_model=ClassifyResponse)
async def classify_event(
    request: ClassifyRequest,
    agent: RAGAgent = Depends(get_agent_dependency)
):
    """
    Classify a company event for a specific user using the RAG agent.
    
    The agent will determine if the event is Important, Good to know, 
    Not relevant, or Noise based on the user's profile and context.
    
    Args:
        request: Classify request with company event and user ID
        agent: RAG agent instance
    
    Returns:
        Classification result with category and reasoning
    """
    try:
        # Format the event information for the query
        # Include user_id in the query to help retrieve user-specific context
        # Convert Pydantic model to dict for JSON serialization
        # Try model_dump() (Pydantic v2) first, fallback to dict() (Pydantic v1)
        try:
            event = request.company_event.model_dump()
        except AttributeError:
            event = request.company_event.dict()
        user_id = request.user_id
        # Generate a UUID if session_id is not provided
        session_id = request.session_id or str(uuid.uuid4())
        
        response = agent.invoke(event, user_id, session_id=session_id)
        
        return ClassifyResponse(classification=response)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error classifying event: {str(e)}"
        )


@app.post("/documents/employee", response_model=EmployeeDocumentResponse)
async def add_employee_document(
    request: EmployeeDocumentRequest,
    agent: RAGAgent = Depends(get_agent_dependency)
):
    """
    Add a document for a specific employee.
    
    Args:
        request: Employee document request with employee_id, title, and text
        agent: RAG agent instance
    
    Returns:
        Response indicating success
    """
    try:
        # Create metadata with employee_id and title
        metadata = {
            "employee_id": request.employee_id,
            "title": request.title
        }
        
        # Add the document
        agent.add_documents([request.text], [metadata])
        
        return EmployeeDocumentResponse(
            message="Employee document added successfully",
            document_id=None
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error adding employee document: {str(e)}"
        )


@app.get("/documents/employee/{employee_id}", response_model=EmployeeDocumentsResponse)
async def get_employee_documents(
    employee_id: str,
    agent: RAGAgent = Depends(get_agent_dependency)
):
    """
    Get all documents for a specific employee.
    
    Args:
        employee_id: Employee ID to filter by
        agent: RAG agent instance
    
    Returns:
        List of documents for the employee
    """
    try:
        vector_store = agent.vector_store
        documents = vector_store.get_documents_by_employee_id(employee_id)
        
        document_list = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in documents
        ]
        
        return EmployeeDocumentsResponse(
            employee_id=employee_id,
            documents=document_list
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving employee documents: {str(e)}"
        )


@app.get("/add-document", response_class=HTMLResponse)
async def add_document_ui():
    """Serve the add employee document UI."""
    return get_add_document_ui()


@app.get("/view-documents", response_class=HTMLResponse)
async def view_documents_ui():
    """Serve the view employee documents UI."""
    return get_view_documents_ui()


def get_add_document_ui() -> str:
    """Get the HTML for the add document UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "add-document.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def get_view_documents_ui() -> str:
    """Get the HTML for the view documents UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "view-documents.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


# Employee CRUD Endpoints
@app.get("/employee", response_model=EmployeeListResponse)
async def list_employees():
    """
    List all employees.
    
    Returns:
        List of all employees
    """
    try:
        persistence = get_employee_persistence()
        employees = persistence.get_all_employees()
        return EmployeeListResponse(
            employees=[EmployeeResponse.from_orm(emp) for emp in employees]
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving employees: {str(e)}"
        )


@app.get("/employee/{employee_id}", response_model=EmployeeResponse)
async def get_employee(employee_id: str):
    """
    Get a specific employee by employee_id.
    
    Args:
        employee_id: Employee ID
    
    Returns:
        Employee data
    """
    try:
        persistence = get_employee_persistence()
        employee = persistence.get_employee(employee_id)
        if not employee:
            raise HTTPException(
                status_code=404,
                detail=f"Employee with ID {employee_id} not found"
            )
        return EmployeeResponse.from_orm(employee)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving employee: {str(e)}"
        )


@app.post("/employee", response_model=EmployeeResponse, status_code=201)
async def create_employee(employee: EmployeeCreate):
    """
    Create a new employee.
    
    Args:
        employee: Employee data
    
    Returns:
        Created employee data
    """
    try:
        persistence = get_employee_persistence()
        # Check if employee_id already exists
        existing = persistence.get_employee(employee.employee_id)
        if existing:
            raise HTTPException(
                status_code=400,
                detail=f"Employee with ID {employee.employee_id} already exists"
            )
        
        new_employee = persistence.create_employee(
            employee_id=employee.employee_id,
            name=employee.name,
            role=employee.role,
            level=employee.level,
            department=employee.department,
            slack_user_id=employee.slack_user_id,
            background_info=employee.background_info,
            history_with_company=employee.history_with_company
        )
        return EmployeeResponse.from_orm(new_employee)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error creating employee: {str(e)}"
        )


@app.put("/employee/{employee_id}", response_model=EmployeeResponse)
async def update_employee(employee_id: str, employee_update: EmployeeUpdate):
    """
    Update an employee.
    
    Args:
        employee_id: Employee ID to update
        employee_update: Updated employee data
    
    Returns:
        Updated employee data
    """
    try:
        persistence = get_employee_persistence()
        updated_employee = persistence.update_employee(
            employee_id=employee_id,
            name=employee_update.name,
            role=employee_update.role,
            level=employee_update.level,
            department=employee_update.department,
            slack_user_id=employee_update.slack_user_id,
            background_info=employee_update.background_info,
            history_with_company=employee_update.history_with_company
        )
        if not updated_employee:
            raise HTTPException(
                status_code=404,
                detail=f"Employee with ID {employee_id} not found"
            )
        return EmployeeResponse.from_orm(updated_employee)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error updating employee: {str(e)}"
        )


@app.delete("/employee/{employee_id}", status_code=204)
async def delete_employee(employee_id: str):
    """
    Delete an employee.
    
    Args:
        employee_id: Employee ID to delete
    
    Returns:
        No content on success
    """
    try:
        persistence = get_employee_persistence()
        deleted = persistence.delete_employee(employee_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail=f"Employee with ID {employee_id} not found"
            )
        return None
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting employee: {str(e)}"
        )


@app.get("/employees", response_class=HTMLResponse)
async def employees_ui():
    """Serve the employees list UI."""
    return get_employees_ui()


@app.get("/employees/add", response_class=HTMLResponse)
async def add_employee_ui():
    """Serve the add employee UI."""
    return get_add_employee_ui()


@app.get("/employees/edit/{employee_id}", response_class=HTMLResponse)
async def edit_employee_ui(employee_id: str):
    """Serve the edit employee UI."""
    return get_edit_employee_ui()


@app.get("/employees/view/{employee_id}", response_class=HTMLResponse)
async def view_employee_ui(employee_id: str):
    """Serve the view employee UI."""
    return get_view_employee_ui()


def get_employees_ui() -> str:
    """Get the HTML for the employees list UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "employees.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def get_add_employee_ui() -> str:
    """Get the HTML for the add employee UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "add-employee.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def get_edit_employee_ui() -> str:
    """Get the HTML for the edit employee UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "edit-employee.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def get_view_employee_ui() -> str:
    """Get the HTML for the view employee UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "view-employee.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


# Event CRUD Endpoints
@app.get("/event", response_model=EventListResponse)
async def list_events():
    """
    List all events.
    
    Returns:
        List of all events
    """
    try:
        persistence = get_event_persistence()
        events = persistence.get_all_events()
        return EventListResponse(
            events=[EventResponse.from_orm(event) for event in events]
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving events: {str(e)}"
        )


@app.get("/event/{event_id}", response_model=EventResponse)
async def get_event(event_id: str):
    """
    Get a specific event by event_id.
    
    Args:
        event_id: Event ID (UUID)
    
    Returns:
        Event data
    """
    try:
        persistence = get_event_persistence()
        event = persistence.get_event(event_id)
        if not event:
            raise HTTPException(
                status_code=404,
                detail=f"Event with ID {event_id} not found"
            )
        return EventResponse.from_orm(event)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving event: {str(e)}"
        )


@app.post("/event", response_model=EventResponse, status_code=201)
async def create_event(event: EventCreate):
    """
    Create a new event.
    
    Args:
        event: Event data
    
    Returns:
        Created event data
    """
    try:
        persistence = get_event_persistence()
        # Verify that the author (employee_id) exists if provided
        author = event.author.strip() if event.author and event.author.strip() else None
        if author:
            employee_persistence = get_employee_persistence()
            employee = employee_persistence.get_employee(author)
            if not employee:
                raise HTTPException(
                    status_code=400,
                    detail=f"Author with employee_id {author} does not exist"
                )
        
        new_event = persistence.create_event(
            event_title=event.event_title,
            event_details=event.event_details,
            author=author,
            label=event.label
        )
        return EventResponse.from_orm(new_event)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error creating event: {str(e)}"
        )


@app.put("/event/{event_id}", response_model=EventResponse)
async def update_event(event_id: str, event_update: EventUpdate):
    """
    Update an event.
    
    Args:
        event_id: Event ID to update
        event_update: Updated event data
    
    Returns:
        Updated event data
    """
    try:
        persistence = get_event_persistence()
        
        # If author is being updated, verify it exists
        author = event_update.author.strip() if event_update.author and event_update.author.strip() else None
        if author is not None:
            employee_persistence = get_employee_persistence()
            employee = employee_persistence.get_employee(author)
            if not employee:
                raise HTTPException(
                    status_code=400,
                    detail=f"Author with employee_id {author} does not exist"
                )
        
        updated_event = persistence.update_event(
            event_id=event_id,
            event_title=event_update.event_title,
            event_details=event_update.event_details,
            author=author,
            label=event_update.label,
            processed=event_update.processed
        )
        if not updated_event:
            raise HTTPException(
                status_code=404,
                detail=f"Event with ID {event_id} not found"
            )
        return EventResponse.from_orm(updated_event)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error updating event: {str(e)}"
        )


@app.delete("/event/{event_id}", status_code=204)
async def delete_event(event_id: str):
    """
    Delete an event.
    
    Args:
        event_id: Event ID to delete
    
    Returns:
        No content on success
    """
    try:
        persistence = get_event_persistence()
        deleted = persistence.delete_event(event_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail=f"Event with ID {event_id} not found"
            )
        return None
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting event: {str(e)}"
        )


@app.get("/employee/find", response_model=EmployeeListResponse)
async def find_employees(q: Optional[str] = None):
    """
    Find employees by search query.
    
    Args:
        q: Optional search query to filter employees by name, employee_id, or role
    
    Returns:
        List of matching employees
    """
    try:
        persistence = get_employee_persistence()
        all_employees = persistence.get_all_employees()
        
        if q:
            q_lower = q.lower()
            filtered = [
                emp for emp in all_employees
                if q_lower in emp.name.lower() 
                or q_lower in emp.employee_id.lower()
                or q_lower in (emp.role or "").lower()
            ]
            return EmployeeListResponse(
                employees=[EmployeeResponse.from_orm(emp) for emp in filtered]
            )
        else:
            return EmployeeListResponse(
                employees=[EmployeeResponse.from_orm(emp) for emp in all_employees]
            )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error finding employees: {str(e)}"
        )


@app.get("/event/find", response_model=EventListResponse)
async def find_events(q: Optional[str] = None):
    """
    Find events by search query.
    
    Args:
        q: Optional search query to filter events by title, details, or label
    
    Returns:
        List of matching events
    """
    try:
        persistence = get_event_persistence()
        all_events = persistence.get_all_events()
        
        if q:
            q_lower = q.lower()
            filtered = [
                event for event in all_events
                if q_lower in (event.event_title or "").lower()
                or q_lower in event.event_details.lower()
                or q_lower in (event.label or "").lower()
            ]
            return EventListResponse(
                events=[EventResponse.from_orm(event) for event in filtered]
            )
        else:
            return EventListResponse(
                events=[EventResponse.from_orm(event) for event in all_events]
            )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error finding events: {str(e)}"
        )


@app.get("/events", response_class=HTMLResponse)
async def events_ui():
    """Serve the events list UI."""
    return get_events_ui()


@app.get("/events/add", response_class=HTMLResponse)
async def add_event_ui():
    """Serve the add event UI."""
    return get_add_event_ui()


@app.get("/events/edit/{event_id}", response_class=HTMLResponse)
async def edit_event_ui(event_id: str):
    """Serve the edit event UI."""
    return get_edit_event_ui()


@app.get("/events/view/{event_id}", response_class=HTMLResponse)
async def view_event_ui(event_id: str):
    """Serve the view event UI."""
    return get_view_event_ui()


def get_events_ui() -> str:
    """Get the HTML for the events list UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "events.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def get_add_event_ui() -> str:
    """Get the HTML for the add event UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "add-event.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def get_edit_event_ui() -> str:
    """Get the HTML for the edit event UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "edit-event.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def get_view_event_ui() -> str:
    """Get the HTML for the view event UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "view-event.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


# Notification endpoints
@app.get("/notification", response_model=NotificationListResponse)
async def list_notifications():
    """
    List all notifications.
    
    Returns:
        List of all notifications
    """
    try:
        persistence = get_notification_persistence()
        notifications = persistence.get_all_notifications()
        return NotificationListResponse(
            notifications=[NotificationResponse.from_orm(notif) for notif in notifications]
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving notifications: {str(e)}"
        )


@app.get("/notification/{notification_id}", response_model=NotificationResponse)
async def get_notification(notification_id: str):
    """
    Get a specific notification by ID.
    
    Args:
        notification_id: Notification ID (UUID)
    
    Returns:
        Notification data
    """
    try:
        persistence = get_notification_persistence()
        notification = persistence.get_notification(notification_id)
        if not notification:
            raise HTTPException(
                status_code=404,
                detail=f"Notification with ID {notification_id} not found"
            )
        return NotificationResponse.from_orm(notification)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving notification: {str(e)}"
        )


@app.post("/notification", response_model=NotificationResponse, status_code=201)
async def create_notification(notification: NotificationCreate):
    """
    Create a new notification.
    
    Args:
        notification: Notification data
    
    Returns:
        Created notification data
    """
    try:
        persistence = get_notification_persistence()
        
        # Verify event exists
        event_persistence = get_event_persistence()
        event = event_persistence.get_event(notification.event_id)
        if not event:
            raise HTTPException(
                status_code=400,
                detail=f"Event with ID {notification.event_id} does not exist"
            )
        
        # Verify user (employee) exists
        employee_persistence = get_employee_persistence()
        employee = employee_persistence.get_employee(notification.user_id)
        if not employee:
            raise HTTPException(
                status_code=400,
                detail=f"User (employee) with ID {notification.user_id} does not exist"
            )
        
        new_notification = persistence.create_notification(
            event_id=notification.event_id,
            user_id=notification.user_id,
            text=notification.text,
            processed=notification.processed,
            importance=notification.importance,
            classification_reason=notification.classification_reason
        )
        return NotificationResponse.from_orm(new_notification)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error creating notification: {str(e)}"
        )


@app.put("/notification/{notification_id}", response_model=NotificationResponse)
async def update_notification(notification_id: str, notification_update: NotificationUpdate):
    """
    Update a notification.
    
    Args:
        notification_id: Notification ID to update
        notification_update: Updated notification data
    
    Returns:
        Updated notification data
    """
    try:
        persistence = get_notification_persistence()
        
        # If event_id is being updated, verify it exists
        if notification_update.event_id is not None:
            event_persistence = get_event_persistence()
            event = event_persistence.get_event(notification_update.event_id)
            if not event:
                raise HTTPException(
                    status_code=400,
                    detail=f"Event with ID {notification_update.event_id} does not exist"
                )
        
        # If user_id is being updated, verify it exists
        if notification_update.user_id is not None:
            employee_persistence = get_employee_persistence()
            employee = employee_persistence.get_employee(notification_update.user_id)
            if not employee:
                raise HTTPException(
                    status_code=400,
                    detail=f"User (employee) with ID {notification_update.user_id} does not exist"
                )
        
        updated_notification = persistence.update_notification(
            notification_id=notification_id,
            event_id=notification_update.event_id,
            user_id=notification_update.user_id,
            text=notification_update.text,
            processed=notification_update.processed,
            importance=notification_update.importance,
            classification_reason=notification_update.classification_reason
        )
        if not updated_notification:
            raise HTTPException(
                status_code=404,
                detail=f"Notification with ID {notification_id} not found"
            )
        return NotificationResponse.from_orm(updated_notification)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error updating notification: {str(e)}"
        )


@app.delete("/notification/{notification_id}", status_code=204)
async def delete_notification(notification_id: str):
    """
    Delete a notification.
    
    Args:
        notification_id: Notification ID to delete
    
    Returns:
        No content on success
    """
    try:
        persistence = get_notification_persistence()
        deleted = persistence.delete_notification(notification_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail=f"Notification with ID {notification_id} not found"
            )
        return None
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting notification: {str(e)}"
        )


@app.get("/notifications", response_class=HTMLResponse)
async def notifications_ui():
    """Serve the notifications list UI."""
    return get_notifications_ui()


@app.get("/notifications/add", response_class=HTMLResponse)
async def add_notification_ui():
    """Serve the add notification UI."""
    return get_add_notification_ui()


@app.get("/notifications/edit/{notification_id}", response_class=HTMLResponse)
async def edit_notification_ui(notification_id: str):
    """Serve the edit notification UI."""
    return get_edit_notification_ui()


@app.get("/notifications/view/{notification_id}", response_class=HTMLResponse)
async def view_notification_ui(notification_id: str):
    """Serve the view notification UI."""
    return get_view_notification_ui()


def get_notifications_ui() -> str:
    """Get the HTML for the notifications list UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "notifications.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def get_add_notification_ui() -> str:
    """Get the HTML for the add notification UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "add-notification.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def get_edit_notification_ui() -> str:
    """Get the HTML for the edit notification UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "edit-notification.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def get_view_notification_ui() -> str:
    """Get the HTML for the view notification UI."""
    current_dir = Path(__file__).parent
    html_path = current_dir / "public" / "view-notification.html"
    
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return f"<html><body><h1>Error</h1><p>UI file not found at {html_path}</p></body></html>"
    except Exception as e:
        return f"<html><body><h1>Error</h1><p>Failed to load UI: {str(e)}</p></body></html>"


def _extract_importance_from_response(response: str) -> str:
    """
    Extract the importance/category from the agent response.
    
    The agent should return a classification like "Important", "Good to know", 
    "Not relevant", or "Noise". It may be in JSON format or plain text.
    
    Args:
        response: Agent response string
        
    Returns:
        Extracted importance string, defaults to "Not relevant" if not found
    """
    # Try to parse as JSON first
    try:
        # Look for JSON in the response
        json_match = re.search(r'\{[^}]*"category"[^}]*\}', response, re.IGNORECASE)
        if json_match:
            json_str = json_match.group(0)
            parsed = json.loads(json_str)
            if "category" in parsed:
                return parsed["category"]
    except (json.JSONDecodeError, KeyError):
        pass
    
    # Try to find category in array format
    try:
        json_match = re.search(r'\[[^\]]*\{[^}]*"category"[^}]*\}[^\]]*\]', response, re.IGNORECASE | re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            parsed = json.loads(json_str)
            if isinstance(parsed, list) and len(parsed) > 0 and "category" in parsed[0]:
                return parsed[0]["category"]
    except (json.JSONDecodeError, KeyError, IndexError):
        pass
    
    # Try to extract from plain text
    importance_keywords = {
        "Important": ["important", "impacts", "immediate attention"],
        "Good to know": ["good to know", "should know", "related"],
        "Not relevant": ["not relevant", "not related"],
        "Noise": ["noise", "not related to the user"]
    }
    
    response_lower = response.lower()
    for importance, keywords in importance_keywords.items():
        if any(keyword in response_lower for keyword in keywords):
            return importance
    
    # Default fallback
    return "Not relevant"


def _extract_reasoning_from_response(response: str) -> Optional[str]:
    """
    Extract the reasoning from the agent response.
    
    The agent should return a reasoning field in JSON format or plain text.
    
    Args:
        response: Agent response string
        
    Returns:
        Extracted reasoning string, or None if not found
    """
    # Try to parse as JSON first (array format from prompt)
    try:
        # Look for JSON array with reasoning field
        json_match = re.search(r'\[[^\]]*\{[^}]*"reasoning"[^}]*\}[^\]]*\]', response, re.IGNORECASE | re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            parsed = json.loads(json_str)
            if isinstance(parsed, list) and len(parsed) > 0 and "reasoning" in parsed[0]:
                return parsed[0]["reasoning"]
    except (json.JSONDecodeError, KeyError, IndexError):
        pass
    
    # Try to find single object with reasoning
    try:
        json_match = re.search(r'\{[^}]*"reasoning"[^}]*\}', response, re.IGNORECASE | re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            parsed = json.loads(json_str)
            if "reasoning" in parsed:
                return parsed["reasoning"]
    except (json.JSONDecodeError, KeyError):
        pass
    
    # If no JSON found, return None (reasoning is typically in structured format)
    return None


@app.post("/notifications/batch-process", response_model=BatchProcessResponse)
async def batch_process_notifications(
    agent: RAGAgent = Depends(get_agent_dependency)
):
    """
    Process all events and create notifications for all users.
    
    For each event and each user combination:
    1. Invokes the agent to classify the event for that user
    2. Creates a notification with the event details and classification
    
    Args:
        agent: RAG agent instance
    
    Returns:
        Batch processing result with counts
    """
    try:
        # Get all events and employees
        event_persistence = get_event_persistence()
        employee_persistence = get_employee_persistence()
        notification_persistence = get_notification_persistence()
        
        events = event_persistence.get_all_events()
        employees = employee_persistence.get_all_employees()
        
        notifications_created = 0
        
        # Process each event-employee combination
        for event in events:
            for employee in employees:
                try:
                    # Format event for agent (matching CompanyEvent model)
                    event_dict = {
                        "title": event.event_title or "",
                        "description": event.event_details,
                        "source": None,
                        "label": event.label
                    }
                    
                    # Generate unique session ID for each classification
                    session_id = f"batch_{event.event_id}_{employee.employee_id}_{uuid.uuid4()}"
                    
                    # Invoke agent to classify the event
                    response = agent.invoke(event_dict, employee.employee_id, session_id=session_id)
                    
                    # Extract importance and reasoning from response
                    importance = _extract_importance_from_response(response)
                    reasoning = _extract_reasoning_from_response(response)
                    
                    # Create notification
                    notification_persistence.create_notification(
                        event_id=event.event_id,
                        user_id=employee.employee_id,
                        text=event.event_details,
                        processed=False,
                        importance=importance,
                        classification_reason=reasoning
                    )
                    
                    notifications_created += 1
                    
                except Exception as e:
                    # Log error but continue processing other combinations
                    print(f"Error processing event {event.event_id} for employee {employee.employee_id}: {str(e)}")
                    continue
        
        return BatchProcessResponse(
            message="Batch processing completed",
            events_processed=len(events),
            employees_processed=len(employees),
            notifications_created=notifications_created
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error in batch processing: {str(e)}"
        )

