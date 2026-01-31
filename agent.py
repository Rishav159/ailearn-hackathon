"""LangGraph RAG agent implementation."""
from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from llm_providers import get_llm_provider, LLMProvider
from chat_persistence import get_chat_persistence
from employee_db import get_employee_persistence
import yaml
import json

class AgentState(TypedDict):
    """State for the RAG agent."""
    messages: Annotated[List[BaseMessage], add_messages]
    context: str
    user_id: str
    event: object


class RAGAgent:
    """RAG agent using LangGraph."""
    
    def __init__(self, llm_provider: LLMProvider = None):
        """
        Initialize RAG agent.
        
        Args:
            llm_provider: LLM provider instance (defaults to configured provider)
        """
        self.llm_provider = llm_provider or get_llm_provider()
        self.chat_persistence = get_chat_persistence()
        
        # System prompt for the agent
        with open("prompts.yml", "r") as f:
            prompts = yaml.load(f, Loader=yaml.FullLoader)
        self.system_prompt = prompts["system_prompt"].strip()
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _retrieve_context(self, query: str, state: AgentState, k: int = 4) -> str:
        """
        Retrieve relevant context from SQL database for user.
        Retrieves employee information from SQL database using user_id.
        
        Args:
            query: User query
            state: Agent state containing user_id
            k: Number of documents to retrieve per search (unused, kept for compatibility)
        
        Returns:
            Formatted context string
        """
        employee_id = state.get("user_id")
        context_parts = []
        
        # Get employee information from SQL database
        if employee_id:
            employee_persistence = get_employee_persistence()
            employee = employee_persistence.get_employee(employee_id)
            
            if employee:
                employee_context = []
                employee_context.append(f"Employee Information:")
                employee_context.append(f"Name: {employee.name}")
                employee_context.append(f"Role: {employee.role}")
                employee_context.append(f"Level: {employee.level}")
                employee_context.append(f"Department: {employee.department}")
                
                if employee.background_info:
                    employee_context.append(f"Background Information: {employee.background_info}")
                
                if employee.history_with_company:
                    employee_context.append(f"History with Company: {employee.history_with_company}")
                
                context_parts.append("\n".join(employee_context))
        
        if not context_parts:
            return "No relevant context found."
        
        return "\n\n".join(context_parts)
    
    def _retrieve_node(self, state: AgentState) -> AgentState:
        """
        Node to retrieve relevant context.
        
        Args:
            state: Current agent state
        
        Returns:
            Updated state with context
        """
        # Get the last user message
        last_message = state["messages"][-1]
        if isinstance(last_message, HumanMessage):
            query = last_message.content
            context = self._retrieve_context(query, state)
            return {"context": context}
        return {"context": ""}
    
    def _generate_node(self, state: AgentState) -> AgentState:
        """
        Node to generate response using LLM.
        
        Args:
            state: Current agent state
        
        Returns:
            Updated state with AI response
        """
        messages = state["messages"]
        context = state.get("context", "")
        
        # Build prompt with context
        if context:
            context_message = SystemMessage(
                content=f"{self.system_prompt}\n\nRelevant Context:\n{context}"
            )
            prompt_messages = [context_message] + messages
        else:
            prompt_messages = [SystemMessage(content=self.system_prompt)] + messages
        
        # Generate response
        response_text = self.llm_provider.invoke(prompt_messages)
        response_message = AIMessage(content=response_text)
        
        return {"messages": [response_message]}
    
    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph state graph.
        
        Returns:
            Compiled graph
        """
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)
        
        # Set entry point
        workflow.set_entry_point("retrieve")
        
        # Add edges
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        
        # Compile graph
        return workflow.compile()
    
    def invoke(self, event: object, user_id: str, session_id: str = "default") -> str:
        """
        Invoke the agent with a query.
        
        Args:
            event: Event object
            user_id: User ID
            session_id: Chat session identifier
        
        Returns:
            Agent response
        """
        # Load chat history
        history = self.chat_persistence.get_messages(session_id)
        messages = []
        
        # Convert history to message objects
        for msg in history:
            if msg.role == "user":
                messages.append(HumanMessage(content=msg.content))
            elif msg.role == "assistant":
                messages.append(AIMessage(content=msg.content))
        query = f"""
            Event: {json.dumps(event)}\n\n
            User ID: {user_id}\n\n
        """
        # Add current user message
        user_message = HumanMessage(content=query)
        messages.append(user_message)
        
        # Save user message
        self.chat_persistence.add_message(session_id, "user", query)
        
        # Run the graph
        initial_state = {
            "messages": messages,
            "context": "",
            "user_id": user_id,
            "event": event
        }
        
        result = self.graph.invoke(initial_state)
        
        # Extract response
        response = result["messages"][-1].content
        
        # Save assistant message
        self.chat_persistence.add_message(session_id, "assistant", response)
        
        return response


# Global agent instance
_agent: RAGAgent = None


def get_agent() -> RAGAgent:
    """Get or create the global agent instance."""
    global _agent
    if _agent is None:
        _agent = RAGAgent()
    return _agent

