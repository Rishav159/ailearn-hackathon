"""Notification database model and persistence layer."""
from sqlalchemy import create_engine, Column, String, Text, ForeignKey, Boolean
from sqlalchemy.orm import sessionmaker, Session, relationship
from typing import List, Optional
import uuid
from config import settings
from db_base import Base
from enums import NotificationImportance


class Notification(Base):
    """Notification model."""
    __tablename__ = "notifications"
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()), nullable=False)
    event_id = Column(String, ForeignKey('events.event_id'), nullable=False, index=True)
    user_id = Column(String, ForeignKey('employees.employee_id'), nullable=False, index=True)
    text = Column(Text, nullable=False)
    processed = Column(Boolean, nullable=False, default=False)
    importance = Column(String, nullable=True)
    classification_reason = Column(Text, nullable=True)
    
    # Relationships for easier access
    event = relationship("Event", foreign_keys=[event_id])
    employee = relationship("Employee", foreign_keys=[user_id])


class NotificationPersistence:
    """Manages notification persistence."""
    
    def __init__(self, database_url: Optional[str] = None):
        """
        Initialize notification persistence.
        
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
    
    def create_notification(
        self,
        event_id: str,
        user_id: str,
        text: str,
        processed: bool = False,
        importance: Optional[str] = None,
        classification_reason: Optional[str] = None
    ) -> Notification:
        """
        Create a new notification.
        
        Args:
            event_id: Event ID (FK to events)
            user_id: User ID (FK to employees)
            text: Notification text (mandatory)
            processed: Processed flag (defaults to False)
            importance: Optional importance level
            classification_reason: Optional reasoning for the classification
        
        Returns:
            Created Notification object
        """
        db = self.get_session()
        try:
            notification = Notification(
                id=str(uuid.uuid4()),
                event_id=event_id,
                user_id=user_id,
                text=text,
                processed=processed,
                importance=importance,
                classification_reason=classification_reason
            )
            db.add(notification)
            db.commit()
            db.refresh(notification)
            return notification
        finally:
            db.close()
    
    def get_notification(self, notification_id: str) -> Optional[Notification]:
        """
        Get a notification by ID.
        
        Args:
            notification_id: Notification ID (UUID)
        
        Returns:
            Notification object or None if not found
        """
        db = self.get_session()
        try:
            return db.query(Notification).filter(Notification.id == notification_id).first()
        finally:
            db.close()
    
    def get_all_notifications(self) -> List[Notification]:
        """
        Get all notifications.
        
        Returns:
            List of all Notification objects ordered by id
        """
        db = self.get_session()
        try:
            return db.query(Notification).order_by(Notification.id).all()
        finally:
            db.close()
    
    def get_notifications_by_event(self, event_id: str) -> List[Notification]:
        """
        Get all notifications for a specific event.
        
        Args:
            event_id: Event ID
        
        Returns:
            List of Notification objects
        """
        db = self.get_session()
        try:
            return db.query(Notification).filter(Notification.event_id == event_id).order_by(Notification.id).all()
        finally:
            db.close()
    
    def get_notifications_by_user(self, user_id: str) -> List[Notification]:
        """
        Get all notifications for a specific user.
        
        Args:
            user_id: User ID (employee_id)
        
        Returns:
            List of Notification objects
        """
        db = self.get_session()
        try:
            return db.query(Notification).filter(Notification.user_id == user_id).order_by(Notification.id).all()
        finally:
            db.close()
    
    def update_notification(
        self,
        notification_id: str,
        event_id: Optional[str] = None,
        user_id: Optional[str] = None,
        text: Optional[str] = None,
        processed: Optional[bool] = None,
        importance: Optional[str] = None,
        classification_reason: Optional[str] = None
    ) -> Optional[Notification]:
        """
        Update a notification.
        
        Args:
            notification_id: Notification ID to update
            event_id: Optional new event ID
            user_id: Optional new user ID
            text: Optional new text
            processed: Optional processed flag
            importance: Optional importance level
            classification_reason: Optional reasoning for the classification
        
        Returns:
            Updated Notification object or None if not found
        """
        db = self.get_session()
        try:
            notification = db.query(Notification).filter(Notification.id == notification_id).first()
            if not notification:
                return None
            
            if event_id is not None:
                notification.event_id = event_id
            if user_id is not None:
                notification.user_id = user_id
            if text is not None:
                notification.text = text
            if processed is not None:
                notification.processed = processed
            if importance is not None:
                notification.importance = importance
            if classification_reason is not None:
                notification.classification_reason = classification_reason
            
            db.commit()
            db.refresh(notification)
            return notification
        finally:
            db.close()
    
    def delete_notification(self, notification_id: str) -> bool:
        """
        Delete a notification.
        
        Args:
            notification_id: Notification ID to delete
        
        Returns:
            True if deleted, False otherwise
        """
        db = self.get_session()
        try:
            notification = db.query(Notification).filter(Notification.id == notification_id).first()
            if not notification:
                return False
            
            db.delete(notification)
            db.commit()
            return True
        finally:
            db.close()
    
    def delete_all_notifications(self) -> int:
        """
        Delete all notifications from the database.
        
        Returns:
            Number of notifications deleted
        """
        db = self.get_session()
        try:
            count = db.query(Notification).count()
            db.query(Notification).delete()
            db.commit()
            return count
        finally:
            db.close()


# Global notification persistence instance
_notification_persistence: Optional[NotificationPersistence] = None


def get_notification_persistence() -> NotificationPersistence:
    """Get or create the global notification persistence instance."""
    global _notification_persistence
    if _notification_persistence is None:
        _notification_persistence = NotificationPersistence()
    return _notification_persistence

