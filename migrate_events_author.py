"""Migration script to make author column nullable in events table."""
from sqlalchemy import create_engine, text
from config import settings
import sys

def migrate_events_author():
    """
    Migrate the events table to make author column nullable.
    
    PostgreSQL supports ALTER COLUMN, so we can modify the column directly.
    """
    database_url = settings.database_url
    engine = create_engine(database_url)
    
    # First check if migration is needed (read-only operations)
    with engine.connect() as conn:
        # Check if events table exists
        result = conn.execute(text("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public' AND table_name = 'events'
        """))
        table_exists = result.fetchone() is not None
        
        if not table_exists:
            print("Events table does not exist. No migration needed.")
            return
        
        # Check if author column exists and is nullable
        result = conn.execute(text("""
            SELECT is_nullable 
            FROM information_schema.columns 
            WHERE table_schema = 'public' 
            AND table_name = 'events' 
            AND column_name = 'author'
        """))
        row = result.fetchone()
        
        if not row:
            print("Author column does not exist. No migration needed.")
            return
        
        if row[0] == 'YES':
            print("Author column is already nullable. No migration needed.")
            return
    
    # Now perform the migration with a transaction
    print("Migrating events table to make author column nullable...")
    with engine.begin() as conn:
        # PostgreSQL supports ALTER COLUMN to make it nullable
        conn.execute(text("ALTER TABLE events ALTER COLUMN author DROP NOT NULL"))
    
    print("Migration completed successfully!")


if __name__ == "__main__":
    try:
        migrate_events_author()
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

