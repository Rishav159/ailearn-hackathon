#!/usr/bin/env python3
"""CLI utility for managing the vector database via API and SQL database operations."""
import json
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import requests
from requests.exceptions import RequestException

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import for direct database operations
# Note: We need to import all related models for SQLAlchemy relationships to work
try:
    # Import related models first so SQLAlchemy can resolve relationships
    from employee_db import Employee  # noqa: F401
    from events_db import Event  # noqa: F401
    from notifications_db import get_notification_persistence
    DB_AVAILABLE = True
except ImportError as e:
    DB_AVAILABLE = False
    _import_error = e


class VectorStoreClient:
    """Client for interacting with the vector store API."""
    
    def __init__(self, api_url: str = "http://localhost:8000"):
        """
        Initialize the client.
        
        Args:
            api_url: Base URL of the API server
        """
        self.api_url = api_url.rstrip('/')
    
    def check_health(self) -> bool:
        """Check if the API server is running."""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            response.raise_for_status()
            return response.json().get("status") == "healthy"
        except RequestException:
            return False
    
    def add_documents(self, texts: List[str], metadatas: Optional[List[Dict[str, str]]] = None) -> bool:
        """
        Add documents to the vector store.
        
        Args:
            texts: List of document texts
            metadatas: Optional list of metadata dictionaries
        
        Returns:
            True if successful, False otherwise
        """
        endpoint = f"{self.api_url}/documents"
        payload = {
            "texts": texts,
            "metadatas": metadatas if metadatas else None
        }
        
        try:
            response = requests.post(endpoint, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            print(f"✓ Successfully added {result['documents_added']} documents")
            print(f"  Message: {result['message']}")
            return True
        except RequestException as e:
            print(f"✗ Error adding documents: {e}")
            self._print_error_details(e)
            return False
    
    def delete_documents(self, ids: List[str]) -> bool:
        """
        Delete documents by IDs.
        
        Args:
            ids: List of document IDs to delete
        
        Returns:
            True if successful, False otherwise
        """
        endpoint = f"{self.api_url}/documents"
        payload = {"ids": ids}
        
        try:
            response = requests.delete(endpoint, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            print(f"✓ {result['message']}")
            return result.get('success', False)
        except RequestException as e:
            print(f"✗ Error deleting documents: {e}")
            self._print_error_details(e)
            return False
    
    def reset_store(self) -> bool:
        """
        Reset the vector store (delete all documents).
        
        Returns:
            True if successful, False otherwise
        """
        endpoint = f"{self.api_url}/documents/reset"
        
        try:
            response = requests.delete(endpoint, timeout=30)
            response.raise_for_status()
            result = response.json()
            print(f"✓ {result['message']}")
            return result.get('success', False)
        except RequestException as e:
            print(f"✗ Error resetting vector store: {e}")
            self._print_error_details(e)
            return False
    
    def get_info(self) -> Optional[Dict[str, Any]]:
        """
        Get information about the vector store.
        
        Returns:
            Dictionary with store information or None if error
        """
        endpoint = f"{self.api_url}/documents/info"
        
        try:
            response = requests.get(endpoint, timeout=10)
            response.raise_for_status()
            return response.json()
        except RequestException as e:
            print(f"✗ Error getting vector store info: {e}")
            self._print_error_details(e)
            return None
    
    def _print_error_details(self, e: RequestException):
        """Print detailed error information."""
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_detail = e.response.json()
                print(f"  Error details: {error_detail}")
            except:
                print(f"  Status code: {e.response.status_code}")


def load_documents(file_path: str) -> tuple[List[str], List[Dict[str, str]]]:
    """
    Load documents from a JSON file.
    
    Expected format:
    {
        "documents": [
            {
                "text": "Document content here...",
                "metadata": {
                    "source": "example.txt",
                    "title": "Example Document"
                }
            }
        ]
    }
    
    Args:
        file_path: Path to the JSON file containing documents
    
    Returns:
        Tuple of (texts list, metadatas list)
    """
    file_path_obj = Path(file_path)
    
    if not file_path_obj.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    with open(file_path_obj, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if "documents" not in data:
        raise ValueError("JSON file must contain a 'documents' key")
    
    texts = []
    metadatas = []
    
    for doc in data["documents"]:
        if "text" not in doc:
            raise ValueError("Each document must have a 'text' field")
        
        texts.append(doc["text"])
        
        # Extract metadata if present
        if "metadata" in doc and doc["metadata"]:
            metadatas.append(doc["metadata"])
        else:
            metadatas.append({})
    
    return texts, metadatas


def cmd_add(args):
    """Handle the 'add' command."""
    client = VectorStoreClient(args.api_url)
    
    # Check server health
    if not args.skip_health_check:
        print("Checking server health...")
        if not client.check_health():
            print(f"✗ Server at {args.api_url} is not responding or unhealthy")
            print("  Make sure the server is running: python main.py")
            sys.exit(1)
        print("✓ Server is healthy")
    
    # Load documents
    print(f"\nLoading documents from {args.file}...")
    try:
        texts, metadatas = load_documents(args.file)
        print(f"✓ Loaded {len(texts)} documents")
    except Exception as e:
        print(f"✗ Error loading documents: {e}")
        sys.exit(1)
    
    # Add documents
    print(f"\nAdding documents to {args.api_url}/documents...")
    success = client.add_documents(texts, metadatas)
    
    if success:
        print("\n✓ Operation completed successfully!")
        sys.exit(0)
    else:
        print("\n✗ Operation failed!")
        sys.exit(1)


def cmd_delete(args):
    """Handle the 'delete' command."""
    client = VectorStoreClient(args.api_url)
    
    # Check server health
    if not args.skip_health_check:
        print("Checking server health...")
        if not client.check_health():
            print(f"✗ Server at {args.api_url} is not responding or unhealthy")
            sys.exit(1)
        print("✓ Server is healthy")
    
    # Load IDs from file or use provided IDs
    if args.file:
        try:
            with open(args.file, 'r') as f:
                data = json.load(f)
                if isinstance(data, list):
                    ids = data
                elif isinstance(data, dict) and "ids" in data:
                    ids = data["ids"]
                else:
                    print("✗ Invalid JSON format. Expected list of IDs or object with 'ids' key.")
                    sys.exit(1)
        except Exception as e:
            print(f"✗ Error loading IDs from file: {e}")
            sys.exit(1)
    elif args.ids:
        ids = args.ids
    else:
        print("✗ Either --file or --ids must be provided")
        sys.exit(1)
    
    if not ids:
        print("✗ No document IDs provided")
        sys.exit(1)
    
    # Confirm deletion
    if not args.force:
        print(f"\n⚠ Warning: This will delete {len(ids)} document(s)")
        response = input("Are you sure? (yes/no): ")
        if response.lower() not in ['yes', 'y']:
            print("Operation cancelled.")
            sys.exit(0)
    
    # Delete documents
    print(f"\nDeleting {len(ids)} document(s)...")
    success = client.delete_documents(ids)
    
    if success:
        print("\n✓ Operation completed successfully!")
        sys.exit(0)
    else:
        print("\n✗ Operation failed!")
        sys.exit(1)


def cmd_reset(args):
    """Handle the 'reset' command."""
    client = VectorStoreClient(args.api_url)
    
    # Check server health
    if not args.skip_health_check:
        print("Checking server health...")
        if not client.check_health():
            print(f"✗ Server at {args.api_url} is not responding or unhealthy")
            sys.exit(1)
        print("✓ Server is healthy")
    
    # Get current info
    info = client.get_info()
    if info:
        print(f"\nCurrent vector store: {info['document_count']} document(s)")
    
    # Confirm reset
    if not args.force:
        print("\n⚠ Warning: This will delete ALL documents in the vector store!")
        response = input("Are you sure? Type 'yes' to confirm: ")
        if response.lower() != 'yes':
            print("Operation cancelled.")
            sys.exit(0)
    
    # Reset store
    print("\nResetting vector store...")
    success = client.reset_store()
    
    if success:
        print("\n✓ Operation completed successfully!")
        sys.exit(0)
    else:
        print("\n✗ Operation failed!")
        sys.exit(1)


def cmd_info(args):
    """Handle the 'info' command."""
    client = VectorStoreClient(args.api_url)
    
    # Check server health
    if not args.skip_health_check:
        print("Checking server health...")
        if not client.check_health():
            print(f"✗ Server at {args.api_url} is not responding or unhealthy")
            sys.exit(1)
        print("✓ Server is healthy")
    
    # Get info
    print("\nFetching vector store information...")
    info = client.get_info()
    
    if info:
        print(f"\n✓ Vector Store Information:")
        print(f"  Documents: {info['document_count']}")
        print(f"  Location: {info['persist_directory']}")
        sys.exit(0)
    else:
        print("\n✗ Failed to retrieve information")
        sys.exit(1)


def cmd_clear_notifications(args):
    """Handle the 'clear-notifications' command."""
    if not DB_AVAILABLE:
        print("✗ Database modules not available. Make sure you're running from the project root.")
        if '_import_error' in globals():
            print(f"  Import error: {_import_error}")
        sys.exit(1)
    
    persistence = get_notification_persistence()
    
    # Get current notification count
    all_notifications = persistence.get_all_notifications()
    count = len(all_notifications)
    
    if count == 0:
        print("✓ No notifications found in the database.")
        sys.exit(0)
    
    # Confirm deletion
    if not args.force:
        print(f"\n⚠ Warning: This will delete ALL {count} notification(s) from the database!")
        response = input("Are you sure? Type 'yes' to confirm: ")
        if response.lower() != 'yes':
            print("Operation cancelled.")
            sys.exit(0)
    
    # Delete all notifications using bulk delete
    print(f"\nDeleting {count} notification(s)...")
    try:
        deleted_count = persistence.delete_all_notifications()
        if deleted_count == count:
            print(f"\n✓ Successfully deleted {deleted_count} notification(s)")
            sys.exit(0)
        else:
            print(f"\n⚠ Warning: Expected to delete {count} but deleted {deleted_count}")
            sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error deleting notifications: {e}")
        sys.exit(1)


def main():
    """Main function with subcommand support."""
    parser = argparse.ArgumentParser(
        description="CLI utility for managing the vector database and SQL database operations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Add documents from a JSON file
  python seeder/utils.py add documents.json

  # Delete specific documents by IDs
  python seeder/utils.py delete --ids doc1 doc2 doc3

  # Reset the entire vector store
  python seeder/utils.py reset

  # Get vector store information
  python seeder/utils.py info

  # Clear all notifications from SQL database
  python seeder/utils.py clear-notifications
        """
    )
    
    parser.add_argument(
        "--api-url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of the API server (default: http://localhost:8000)"
    )
    parser.add_argument(
        "--skip-health-check",
        action="store_true",
        help="Skip server health check"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Add command
    add_parser = subparsers.add_parser('add', help='Add documents to the vector store')
    add_parser.add_argument('file', type=str, help='Path to JSON file containing documents')
    add_parser.set_defaults(func=cmd_add)
    
    # Delete command
    delete_parser = subparsers.add_parser('delete', help='Delete documents from the vector store')
    delete_group = delete_parser.add_mutually_exclusive_group(required=True)
    delete_group.add_argument('--file', type=str, help='JSON file containing list of document IDs')
    delete_group.add_argument('--ids', nargs='+', help='List of document IDs to delete')
    delete_parser.add_argument('--force', action='store_true', help='Skip confirmation prompt')
    delete_parser.set_defaults(func=cmd_delete)
    
    # Reset command
    reset_parser = subparsers.add_parser('reset', help='Reset the vector store (delete all documents)')
    reset_parser.add_argument('--force', action='store_true', help='Skip confirmation prompt')
    reset_parser.set_defaults(func=cmd_reset)
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Get information about the vector store')
    info_parser.set_defaults(func=cmd_info)
    
    # Clear notifications command
    clear_notifications_parser = subparsers.add_parser(
        'clear-notifications', 
        help='Remove all notifications from the SQL database'
    )
    clear_notifications_parser.add_argument(
        '--force', 
        action='store_true', 
        help='Skip confirmation prompt'
    )
    clear_notifications_parser.set_defaults(func=cmd_clear_notifications)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    # Call the appropriate command function
    args.func(args)


if __name__ == "__main__":
    main()
