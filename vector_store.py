"""Vector store for document storage and retrieval."""
from typing import List, Dict, Any, Optional
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import settings
import os


class VectorStore:
    """Manages vector store for RAG retrieval."""
    
    def __init__(self, persist_directory: Optional[str] = None):
        """
        Initialize vector store.
        
        Args:
            persist_directory: Directory to persist the vector store
        """
        self.persist_directory = persist_directory or settings.vector_store_path
        # Convert to absolute path
        self.persist_directory = os.path.abspath(self.persist_directory)
        # Create directory with proper permissions
        os.makedirs(self.persist_directory, mode=0o755, exist_ok=True)
        
        # Ensure the directory is writable
        if not os.access(self.persist_directory, os.W_OK):
            raise PermissionError(
                f"Vector store directory is not writable: {self.persist_directory}. "
                f"Please check permissions."
            )
        
        # Initialize OpenAI embeddings
        if not settings.openai_api_key:
            raise ValueError("OpenAI API key is required for embeddings. Set OPENAI_API_KEY in .env file.")
        
        self.embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key
        )
        
        # Initialize vector store
        # Fix any existing database file permissions before initializing
        self._fix_database_permissions()
        
        # Use a consistent collection name
        collection_name = "rag_collection"
        
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name=collection_name
        )
        
        # After initialization, ensure all database files are writable
        self._fix_database_permissions()
        
        # Text splitter for documents
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
    
    def _fix_database_permissions(self):
        """Fix permissions on existing database files."""
        try:
            # Fix permissions on the directory
            if os.path.exists(self.persist_directory):
                os.chmod(self.persist_directory, 0o755)
            
            # Fix permissions on any existing database files
            for root, dirs, files in os.walk(self.persist_directory):
                for d in dirs:
                    try:
                        dir_path = os.path.join(root, d)
                        os.chmod(dir_path, 0o755)
                    except Exception:
                        pass
                for f in files:
                    try:
                        file_path = os.path.join(root, f)
                        # Make database files writable (644 for files, but ensure write bit is set)
                        # For SQLite databases, we need write permission
                        current_mode = os.stat(file_path).st_mode
                        # Add write permission for owner and group
                        os.chmod(file_path, current_mode | 0o220)
                        # Also try setting to 664 (rw-rw-r--) for database files
                        if f.endswith('.db') or f.endswith('.sqlite') or f.endswith('.sqlite3'):
                            os.chmod(file_path, 0o664)
                        else:
                            os.chmod(file_path, 0o644)
                    except Exception:
                        pass
        except Exception:
            # If we can't fix permissions, continue anyway
            # The actual error will be caught when trying to write
            pass
    
    def _ensure_writable(self):
        """Ensure the vector store directory and files are writable."""
        try:
            # Ensure directory is writable
            if not os.access(self.persist_directory, os.W_OK):
                os.chmod(self.persist_directory, 0o755)
            
            # Fix permissions on all files in the directory
            self._fix_database_permissions()
        except Exception as e:
            raise RuntimeError(
                f"Cannot ensure vector store is writable: {self.persist_directory}. Error: {str(e)}"
            )
    
    def add_documents(self, documents: List[Document], ids: Optional[List[str]] = None):
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects
            ids: Optional list of document IDs
        """
        # Split documents into chunks
        texts = self.text_splitter.split_documents(documents)
        
        # Add to vector store
        if ids:
            # Generate IDs for chunks if original IDs provided
            chunk_ids = [f"{doc_id}_{i}" for doc_id in ids for i in range(len(texts) // len(ids) + 1)]
            chunk_ids = chunk_ids[:len(texts)]
        else:
            chunk_ids = None
        
        self.vectorstore.add_documents(texts, ids=chunk_ids)
        try:
            # Ensure directory is writable before persisting
            self._ensure_writable()
            print(f"Persisting vector store to {self.persist_directory}")
            self.vectorstore.persist()
            # Fix permissions after persisting (in case new files were created)
            self._fix_database_permissions()
        except Exception as e:
            # If persist fails, try to ensure directory permissions
            self._ensure_writable()
            try:
                self.vectorstore.persist()
            except Exception as e2:
                raise RuntimeError(
                    f"Failed to persist vector store. Directory: {self.persist_directory}. "
                    f"Error: {str(e2)}"
                ) from e2
    
    def add_texts(self, texts: List[str], metadatas: Optional[List[Dict[str, Any]]] = None):
        """
        Add raw texts to the vector store.
        
        Args:
            texts: List of text strings
            metadatas: Optional list of metadata dictionaries
        """
        documents = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(texts, metadatas or [{}] * len(texts))
        ]
        self.add_documents(documents)
    
    def similarity_search(self, query: str, k: int = 4, filter: Optional[Dict[str, Any]] = None) -> List[Document]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            k: Number of results to return
            filter: Optional metadata filter dictionary (ChromaDB filter)
        
        Returns:
            List of similar documents
        """
        # Get embedding for the query
        query_embedding = self.embeddings.embed_query(query)
        
        if filter:
            # Use the underlying collection's query method with where clause
            results = self.vectorstore._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=filter
            )
            # Convert results to Document objects
            documents = []
            if results and results.get('ids') and len(results['ids'][0]) > 0:
                for i in range(len(results['ids'][0])):
                    doc_id = results['ids'][0][i]
                    metadata = results['metadatas'][0][i] if results.get('metadatas') else {}
                    content = results['documents'][0][i] if results.get('documents') else ""
                    documents.append(Document(page_content=content, metadata=metadata))
            return documents
        else:
            return self.vectorstore.similarity_search(query, k=k)
    
    def similarity_search_with_score(self, query: str, k: int = 4) -> List[tuple]:
        """
        Search for similar documents with scores.
        
        Args:
            query: Search query
            k: Number of results to return
        
        Returns:
            List of tuples (document, score)
        """
        return self.vectorstore.similarity_search_with_score(query, k=k)
    
    def delete_documents(self, ids: List[str]) -> bool:
        """
        Delete documents by their IDs.
        
        Args:
            ids: List of document IDs to delete
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if not ids:
                return False
            self.vectorstore.delete(ids=ids)
            try:
                self.vectorstore.persist()
            except Exception as e:
                raise RuntimeError(
                    f"Failed to persist after deletion. Directory: {self.persist_directory}. "
                    f"Error: {str(e)}"
                ) from e
            return True
        except Exception:
            return False
    
    def reset(self) -> bool:
        """
        Reset the vector store by deleting all documents.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            import shutil
            # Close/cleanup existing vector store if possible
            try:
                if hasattr(self.vectorstore, '_client'):
                    # Try to close any existing connections
                    pass
            except Exception:
                pass
            
            # Delete the entire vector store directory
            if os.path.exists(self.persist_directory):
                shutil.rmtree(self.persist_directory)
            
            # Recreate the directory with proper permissions
            os.makedirs(self.persist_directory, mode=0o755, exist_ok=True)
            
            # Ensure the directory is writable
            if not os.access(self.persist_directory, os.W_OK):
                raise PermissionError(
                    f"Vector store directory is not writable after reset: {self.persist_directory}"
                )
            
            # Fix permissions on the new directory
            self._fix_database_permissions()
            
            # Use the same collection name as initialization
            collection_name = "rag_collection"
            
            # Reinitialize the vector store with a fresh instance
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=collection_name
            )
            
            # Ensure everything is writable after initialization
            self._ensure_writable()
            
            # Fix permissions on all files after ChromaDB creates them
            self._fix_database_permissions()
            
            # Verify the vector store is working by checking it can be accessed
            try:
                _ = self.vectorstore._collection
            except Exception as e:
                raise RuntimeError(f"Failed to initialize vector store after reset: {str(e)}")
            
            return True
        except Exception as e:
            print(f"Error resetting vector store: {e}")
            return False
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the vector store collection.
        
        Returns:
            Dictionary with collection information
        """
        try:
            collection = self.vectorstore._collection
            count = collection.count() if collection else 0
            return {
                "document_count": count,
                "persist_directory": self.persist_directory
            }
        except Exception:
            return {
                "document_count": 0,
                "persist_directory": self.persist_directory
            }
    
    def get_documents_by_employee_id(self, employee_id: str) -> List[Document]:
        """
        Get all documents for a specific employee_id.
        
        Args:
            employee_id: Employee ID to filter by
        
        Returns:
            List of documents matching the employee_id
        """
        try:
            collection = self.vectorstore._collection
            # Query all documents with matching employee_id
            results = collection.get(
                where={"employee_id": employee_id}
            )
            
            documents = []
            if results and results.get('ids') and len(results['ids']) > 0:
                for i in range(len(results['ids'])):
                    doc_id = results['ids'][i]
                    metadata = results['metadatas'][i] if results.get('metadatas') else {}
                    content = results['documents'][i] if results.get('documents') else ""
                    documents.append(Document(page_content=content, metadata=metadata))
            
            return documents
        except Exception as e:
            print(f"Error getting documents by employee_id: {e}")
            return []


# Global vector store instance
_vector_store: Optional[VectorStore] = None


def get_vector_store(force_reload: bool = False) -> VectorStore:
    """
    Get or create the global vector store instance.
    
    Args:
        force_reload: If True, force recreation of the vector store instance
    
    Returns:
        VectorStore instance
    """
    global _vector_store
    if _vector_store is None or force_reload:
        _vector_store = VectorStore()
    return _vector_store


def reset_global_vector_store():
    """Reset the global vector store instance (useful after reset operation)."""
    global _vector_store
    _vector_store = None

