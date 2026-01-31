"""Migration script to make author column nullable in events table."""
from sqlalchemy import create_engine, text
from config import settings
import sys

def migrate_events_author():
    """
    Migrate the events table to make author column nullable.
    
    SQLite doesn't support ALTER COLUMN directly, so we need to:
    1. Create a new table with the correct schema
    2. Copy data from old table
    3. Drop old table
    4. Rename new table
    """
    database_url = settings.database_url
    engine = create_engine(database_url, connect_args={"check_same_thread": False})
    
    # First check if migration is needed (read-only operations)
    with engine.connect() as conn:
        # Check if events table exists
        result = conn.execute(text("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name='events'
        """))
        table_exists = result.fetchone() is not None
        
        if not table_exists:
            print("Events table does not exist. No migration needed.")
            return
        
        # Check current schema
        result = conn.execute(text("PRAGMA table_info(events)"))
        columns = result.fetchall()
        author_col = next((col for col in columns if col[1] == 'author'), None)
        
        if author_col is None:
            print("Author column does not exist. No migration needed.")
            return
        
        # Get the CREATE TABLE statement to check if author has NOT NULL
        result = conn.execute(text("""
            SELECT sql FROM sqlite_master 
            WHERE type='table' AND name='events'
        """))
        create_sql_row = result.fetchone()
        
        if not create_sql_row or not create_sql_row[0]:
            print("Could not read table schema. Skipping migration.")
            return
        
        create_sql = create_sql_row[0]
        # Check if author column has NOT NULL constraint
        import re
        author_pattern = r'\bauthor\s+[^,)]+'
        match = re.search(author_pattern, create_sql, re.IGNORECASE)
        
        needs_migration = False
        if match:
            author_def = match.group(0)
            # If NOT NULL is in the author column definition, we need to migrate
            if 'not null' in author_def.lower():
                needs_migration = True
        
        if not needs_migration:
            print("Author column is already nullable. No migration needed.")
            return
    
    # Now perform the migration with a transaction
    print("Migrating events table to make author column nullable...")
    with engine.begin() as conn:
        # Create new table with correct schema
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
        
        # Recreate index if it existed
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_events_author ON events(author)"))
    
    print("Migration completed successfully!")


if __name__ == "__main__":
    try:
        migrate_events_author()
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

