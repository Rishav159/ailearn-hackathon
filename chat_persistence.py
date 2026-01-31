"""Chat persistence layer using SQLite."""
from sqlalchemy import create_engine, Column, String, Text, DateTime, Integer
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from datetime import datetime
from typing import List, Optional
from config import settings

Base = declarative_base()


class ChatMessage(Base):
    """Chat message model."""
    __tablename__ = "chat_messages"
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, index=True, nullable=False)
    role = Column(String, nullable=False)  # 'user' or 'assistant'
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)


class ChatPersistence:
    """Manages chat history persistence."""
    
    def __init__(self, database_url: Optional[str] = None):
        """
        Initialize chat persistence.
        
        Args:
            database_url: Database connection URL
        """
        self.database_url = database_url or settings.database_url
        self.engine = create_engine(self.database_url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
    
    def get_session(self) -> Session:
        """Get a database session."""
        return self.SessionLocal()
    
    def add_message(self, session_id: str, role: str, content: str) -> ChatMessage:
        """
        Add a message to chat history.
        
        Args:
            session_id: Chat session identifier
            role: Message role ('user' or 'assistant')
            content: Message content
        
        Returns:
            Created ChatMessage object
        """
        db = self.get_session()
        try:
            message = ChatMessage(
                session_id=session_id,
                role=role,
                content=content,
                timestamp=datetime.utcnow()
            )
            db.add(message)
            db.commit()
            db.refresh(message)
            return message
        finally:
            db.close()
    
    def get_messages(self, session_id: str, limit: Optional[int] = None) -> List[ChatMessage]:
        """
        Get chat messages for a session.
        
        Args:
            session_id: Chat session identifier
            limit: Optional limit on number of messages
        
        Returns:
            List of ChatMessage objects ordered by timestamp
        """
        db = self.get_session()
        try:
            query = db.query(ChatMessage).filter(
                ChatMessage.session_id == session_id
            ).order_by(ChatMessage.timestamp.asc())
            
            if limit:
                query = query.limit(limit)
            
            return query.all()
        finally:
            db.close()
    
    def get_all_sessions(self) -> List[str]:
        """
        Get all unique session IDs.
        
        Returns:
            List of session IDs
        """
        db = self.get_session()
        try:
            sessions = db.query(ChatMessage.session_id).distinct().all()
            return [session[0] for session in sessions]
        finally:
            db.close()
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete all messages for a session.
        
        Args:
            session_id: Chat session identifier
        
        Returns:
            True if deleted, False otherwise
        """
        db = self.get_session()
        try:
            deleted = db.query(ChatMessage).filter(
                ChatMessage.session_id == session_id
            ).delete()
            db.commit()
            return deleted > 0
        finally:
            db.close()


# Global chat persistence instance
_chat_persistence: Optional[ChatPersistence] = None


def get_chat_persistence() -> ChatPersistence:
    """Get or create the global chat persistence instance."""
    global _chat_persistence
    if _chat_persistence is None:
        _chat_persistence = ChatPersistence()
    return _chat_persistence

