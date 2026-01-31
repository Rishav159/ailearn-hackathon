"""Migration script to add classification_reason column to notifications table."""
from sqlalchemy import create_engine, text
from config import settings
import sys

def migrate_notifications_classification_reason():
    """
    Migrate the notifications table to add classification_reason column.
    
    PostgreSQL supports ALTER TABLE ADD COLUMN for adding nullable columns,
    so we can use that approach. If the column already exists, we skip.
    """
    database_url = settings.database_url
    engine = create_engine(database_url)
    
    # First check if migration is needed (read-only operations)
    with engine.connect() as conn:
        # Check if notifications table exists
        result = conn.execute(text("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public' AND table_name = 'notifications'
        """))
        table_exists = result.fetchone() is not None
        
        if not table_exists:
            print("Notifications table does not exist. No migration needed.")
            return
        
        # Check if classification_reason column already exists
        result = conn.execute(text("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_schema = 'public' 
            AND table_name = 'notifications' 
            AND column_name = 'classification_reason'
        """))
        if result.fetchone() is not None:
            print("Classification_reason column already exists. No migration needed.")
            return
    
    # Now perform the migration
    print("Migrating notifications table to add classification_reason column...")
    with engine.begin() as conn:
        # Add the classification_reason column (nullable TEXT)
        conn.execute(text("""
            ALTER TABLE notifications 
            ADD COLUMN IF NOT EXISTS classification_reason TEXT
        """))
    
    print("Migration completed successfully!")


if __name__ == "__main__":
    try:
        migrate_notifications_classification_reason()
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

