"""Migration script to add importance column to notifications table."""
from sqlalchemy import create_engine, text
from config import settings
import sys

def migrate_notifications_importance():
    """
    Migrate the notifications table to add importance column.
    
    SQLite supports ALTER TABLE ADD COLUMN for adding nullable columns,
    so we can use that approach. If the column already exists, we skip.
    """
    database_url = settings.database_url
    engine = create_engine(database_url, connect_args={"check_same_thread": False})
    
    # First check if migration is needed (read-only operations)
    with engine.connect() as conn:
        # Check if notifications table exists
        result = conn.execute(text("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='notifications'
        """))
        table_exists = result.fetchone() is not None
        
        if not table_exists:
            print("Notifications table does not exist. No migration needed.")
            return
        
        # Check if importance column already exists
        result = conn.execute(text("PRAGMA table_info(notifications)"))
        columns = result.fetchall()
        importance_col = next((col for col in columns if col[1] == 'importance'), None)
        
        if importance_col is not None:
            print("Importance column already exists. No migration needed.")
            return
    
    # Now perform the migration
    print("Migrating notifications table to add importance column...")
    with engine.begin() as conn:
        # Add the importance column (nullable String)
        conn.execute(text("""
            ALTER TABLE notifications 
            ADD COLUMN importance TEXT
        """))
    
    print("Migration completed successfully!")


if __name__ == "__main__":
    try:
        migrate_notifications_importance()
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

