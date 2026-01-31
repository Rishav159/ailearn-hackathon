"""Event database model and persistence layer."""
from sqlalchemy import create_engine, Column, String, Text, ForeignKey, Boolean
from sqlalchemy.orm import sessionmaker, Session, relationship
from typing import List, Optional
import uuid
from config import settings
from db_base import Base


class Event(Base):
    """Event model."""
    __tablename__ = "events"
    
    event_id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()), nullable=False)
    event_title = Column(String, nullable=True)
    event_details = Column(Text, nullable=False)
    author = Column(String, ForeignKey('employees.employee_id'), nullable=True, index=True)
    label = Column(String, nullable=True)
    processed = Column(Boolean, nullable=False, default=False)
    
    # Relationship to Employee (optional, for easier access)
    employee = relationship("Employee", foreign_keys=[author])


class EventPersistence:
    """Manages event persistence."""
    
    def __init__(self, database_url: Optional[str] = None):
        """
        Initialize event persistence.
        
        Args:
            database_url: Database connection URL
        """
        self.database_url = database_url or settings.database_url
        self.engine = create_engine(self.database_url, connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self._migrate_processed_column()
    
    def get_session(self) -> Session:
        """Get a database session."""
        return self.SessionLocal()
    
    def _migrate_author_column(self):
        """
        Migrate the events table to make author column nullable if needed.
        This handles the case where the table was created with NOT NULL constraint.
        SQLite doesn't support ALTER COLUMN, so we recreate the table.
        """
        from sqlalchemy import text
        
        try:
            # First check if migration is needed (read-only operations)
            with self.engine.connect() as conn:
                # Check if events table exists
                result = conn.execute(text("""
                    SELECT name FROM sqlite_master 
                    WHERE type='table' AND name='events'
                """))
                if not result.fetchone():
                    return  # Table doesn't exist yet, will be created with correct schema
                
                # Get the CREATE TABLE statement to check current schema
                result = conn.execute(text("""
                    SELECT sql FROM sqlite_master 
                    WHERE type='table' AND name='events'
                """))
                create_sql_row = result.fetchone()
                
                if not create_sql_row or not create_sql_row[0]:
                    return
                
                create_sql = create_sql_row[0]
                # Check if author column has NOT NULL constraint
                import re
                # Find the author column definition
                author_pattern = r'\bauthor\s+[^,)]+'
                match = re.search(author_pattern, create_sql, re.IGNORECASE)
                
                needs_migration = False
                if match:
                    author_def = match.group(0)
                    # If NOT NULL is in the author column definition, we need to migrate
                    if 'not null' in author_def.lower():
                        needs_migration = True
                
                if not needs_migration:
                    return  # Already nullable, no migration needed
            
            # Perform migration with a transaction
            with self.engine.begin() as conn:
                # Create new table with correct schema (author nullable)
                conn.execute(text("""
                    CREATE TABLE events_new (
                        event_id TEXT NOT NULL PRIMARY KEY,
                        event_title TEXT,
                        event_details TEXT NOT NULL,
                        author TEXT,
                        label TEXT,
                        FOREIGN KEY(author) REFERENCES employees(employee_id)
                    )
                """))
                
                # Copy data from old table
                conn.execute(text("""
                    INSERT INTO events_new (event_id, event_title, event_details, author, label)
                    SELECT event_id, event_title, event_details, author, label
                    FROM events
                """))
                
                # Drop old table
                conn.execute(text("DROP TABLE events"))
                
                # Rename new table
                conn.execute(text("ALTER TABLE events_new RENAME TO events"))
                
                # Recreate index
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_events_author ON events(author)"))
        except Exception as e:
            # If migration fails, log but don't crash
            import warnings
            warnings.warn(f"Could not migrate events table author column: {str(e)}. "
                         f"You may need to run migrate_events_author.py manually.")
    
    def _migrate_processed_column(self):
        """
        Migrate the events table to add processed column if it doesn't exist.
        SQLite doesn't support ALTER COLUMN, so we recreate the table.
        """
        from sqlalchemy import text
        
        try:
            # First check if migration is needed (read-only operations)
            with self.engine.connect() as conn:
                # Check if events table exists
                result = conn.execute(text("""
                    SELECT name FROM sqlite_master 
                    WHERE type='table' AND name='events'
                """))
                if not result.fetchone():
                    return  # Table doesn't exist yet, will be created with correct schema
                
                # Check if processed column exists
                result = conn.execute(text("PRAGMA table_info(events)"))
                columns = result.fetchall()
                processed_col = next((col for col in columns if col[1] == 'processed'), None)
                
                if processed_col is not None:
                    return  # Column already exists, no migration needed
            
            # Perform migration with a transaction
            with self.engine.begin() as conn:
                # Get current schema to preserve all columns
                result = conn.execute(text("PRAGMA table_info(events)"))
                columns = result.fetchall()
                column_names = [col[1] for col in columns]
                
                # Create new table with correct schema (including processed column)
                conn.execute(text("""
                    CREATE TABLE events_new (
                        event_id TEXT NOT NULL PRIMARY KEY,
                        event_title TEXT,
                        event_details TEXT NOT NULL,
                        author TEXT,
                        label TEXT,
                        processed INTEGER NOT NULL DEFAULT 0,
                        FOREIGN KEY(author) REFERENCES employees(employee_id)
                    )
                """))
                
                # Copy data from old table (set processed to 0 for existing records)
                conn.execute(text("""
                    INSERT INTO events_new (event_id, event_title, event_details, author, label, processed)
                    SELECT event_id, event_title, event_details, author, label, 0
                    FROM events
                """))
                
                # Drop old table
                conn.execute(text("DROP TABLE events"))
                
                # Rename new table
                conn.execute(text("ALTER TABLE events_new RENAME TO events"))
                
                # Recreate index
                conn.execute(text("CREATE INDEX IF NOT EXISTS ix_events_author ON events(author)"))
        except Exception as e:
            # If migration fails, log but don't crash
            import warnings
            warnings.warn(f"Could not migrate events table processed column: {str(e)}. "
                         f"You may need to run a migration script manually.")
    
    def create_event(
        self,
        event_details: str,
        author: Optional[str] = None,
        event_title: Optional[str] = None,
        label: Optional[str] = None
    ) -> Event:
        """
        Create a new event.
        
        Args:
            event_details: Event details (mandatory)
            author: Employee ID of the author (optional)
            event_title: Optional event title
            label: Optional label
        
        Returns:
            Created Event object
        """
        db = self.get_session()
        try:
            event = Event(
                event_id=str(uuid.uuid4()),
                event_title=event_title,
                event_details=event_details,
                author=author,
                label=label
            )
            db.add(event)
            db.commit()
            db.refresh(event)
            return event
        finally:
            db.close()
    
    def get_event(self, event_id: str) -> Optional[Event]:
        """
        Get an event by event_id.
        
        Args:
            event_id: Event ID (UUID)
        
        Returns:
            Event object or None if not found
        """
        db = self.get_session()
        try:
            return db.query(Event).filter(Event.event_id == event_id).first()
        finally:
            db.close()
    
    def get_all_events(self) -> List[Event]:
        """
        Get all events.
        
        Returns:
            List of all Event objects ordered by event_id
        """
        db = self.get_session()
        try:
            return db.query(Event).order_by(Event.event_id).all()
        finally:
            db.close()
    
    def get_events_by_author(self, author: str) -> List[Event]:
        """
        Get all events by a specific author.
        
        Args:
            author: Employee ID of the author
        
        Returns:
            List of Event objects
        """
        db = self.get_session()
        try:
            return db.query(Event).filter(Event.author == author).order_by(Event.event_id).all()
        finally:
            db.close()
    
    def update_event(
        self,
        event_id: str,
        event_title: Optional[str] = None,
        event_details: Optional[str] = None,
        author: Optional[str] = None,
        label: Optional[str] = None,
        processed: Optional[bool] = None
    ) -> Optional[Event]:
        """
        Update an event.
        
        Args:
            event_id: Event ID to update
            event_title: Optional new event title
            event_details: Optional new event details
            author: Optional new author
            label: Optional new label
            processed: Optional processed flag
        
        Returns:
            Updated Event object or None if not found
        """
        db = self.get_session()
        try:
            event = db.query(Event).filter(Event.event_id == event_id).first()
            if not event:
                return None
            
            if event_title is not None:
                event.event_title = event_title
            if event_details is not None:
                event.event_details = event_details
            if author is not None:
                event.author = author
            if label is not None:
                event.label = label
            if processed is not None:
                event.processed = processed
            
            db.commit()
            db.refresh(event)
            return event
        finally:
            db.close()
    
    def delete_event(self, event_id: str) -> bool:
        """
        Delete an event.
        
        Args:
            event_id: Event ID to delete
        
        Returns:
            True if deleted, False otherwise
        """
        db = self.get_session()
        try:
            event = db.query(Event).filter(Event.event_id == event_id).first()
            if not event:
                return False
            
            db.delete(event)
            db.commit()
            return True
        finally:
            db.close()


# Global event persistence instance
_event_persistence: Optional[EventPersistence] = None


def get_event_persistence() -> EventPersistence:
    """Get or create the global event persistence instance."""
    global _event_persistence
    if _event_persistence is None:
        _event_persistence = EventPersistence()
    return _event_persistence

