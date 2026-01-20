"""
Vector Store Module
Uses ChromaDB for storing and searching report embeddings.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import chromadb
from chromadb.config import Settings
from chromadb.errors import IDAlreadyExistsError
from config import Config


class Report:
    """Represents a report with its metadata and embedding."""
    
    def __init__(self, id: str, name: str, url: str, description: str = ""):
        """
        Initialize a report.
        
        Args:
            id: Unique identifier
            name: Report name
            url: Report URL
            description: Optional description
        """
        self.id = id
        self.name = name
        self.url = url
        self.description = description
        
    def to_dict(self) -> Dict[str, str]:
        """Convert report to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "url": self.url,
            "description": self.description
        }
        
    @classmethod
    def from_dict(cls, data: Dict[str, str]) -> "Report":
        """Create report from dictionary."""
        return cls(
            id=data["id"],
            name=data["name"],
            url=data["url"],
            description=data.get("description", "")
        )


class VectorStore:
    """
    ChromaDB-based vector store for report embeddings.
    
    Stores report names and URLs with precomputed embeddings
    for efficient semantic search.
    """
    
    def __init__(self, config: Config):
        """
        Initialize the vector store.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.chroma_path = config.chroma_path
        self.collection_name = config.chroma_collection_name
        
        self._client: Optional[chromadb.Client] = None
        self._collection: Optional[chromadb.Collection] = None
        
    def initialize(self) -> bool:
        """
        Initialize the ChromaDB client and collection.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create persistent client
            chroma_path = Path(self.chroma_path)
            chroma_path.mkdir(parents=True, exist_ok=True)
            
            self._client = chromadb.PersistentClient(
                path=str(chroma_path),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Get or create collection
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Report embeddings for voice navigation"}
            )
            
            print(f"Vector store initialized. Collection: {self.collection_name}")
            return True
            
        except Exception as e:
            print(f"Failed to initialize vector store: {e}")
            return False
            
    def clear(self) -> None:
        """Clear all data from the collection."""
        if self._collection is not None:
            self._collection.delete(where={})
            print("Vector store cleared.")
            
    def add_report(self, report: Report, embedding: List[float]) -> bool:
        """
        Add a report to the vector store.
        
        Args:
            report: Report object
            embedding: Precomputed embedding vector
            
        Returns:
            True if successful, False otherwise
        """
        if self._collection is None:
            print("Vector store not initialized.")
            return False
            
        try:
            self._collection.add(
                ids=[report.id],
                embeddings=[embedding],
                documents=[report.name],
                metadatas=[report.to_dict()]
            )
            return True
            
        except IDAlreadyExistsError:
            print(f"Report with ID {report.id} already exists.")
            return False
        except Exception as e:
            print(f"Error adding report: {e}")
            return False
            
    def add_reports_batch(self, reports: List[Report], 
                          embeddings: List[List[float]]) -> bool:
        """
        Add multiple reports to the vector store.
        
        Args:
            reports: List of Report objects
            embeddings: List of embedding vectors
            
        Returns:
            True if successful, False otherwise
        """
        if self._collection is None:
            print("Vector store not initialized.")
            return False
            
        try:
            ids = [r.id for r in reports]
            documents = [r.name for r in reports]
            metadatas = [r.to_dict() for r in reports]
            
            self._collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            return True
            
        except Exception as e:
            print(f"Error adding reports batch: {e}")
            return False
            
    def search(self, query_embedding: List[float], 
               n_results: int = 1) -> List[Dict[str, Any]]:
        """
        Search for similar reports.
        
        Args:
            query_embedding: Query embedding vector
            n_results: Number of results to return
            
        Returns:
            List of matching results with metadata and distances
        """
        if self._collection is None:
            print("Vector store not initialized.")
            return []
            
        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["distances", "metadatas", "documents"]
            )
            return results
            
        except Exception as e:
            print(f"Error searching vector store: {e}")
            return []
            
    def get_report(self, report_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a report by ID.
        
        Args:
            report_id: Report identifier
            
        Returns:
            Report data or None if not found
        """
        if self._collection is None:
            return None
            
        try:
            results = self._collection.get(
                ids=[report_id],
                include=["metadatas", "documents"]
            )
            if results["ids"]:
                return {
                    "id": results["ids"][0],
                    "document": results["documents"][0],
                    "metadata": results["metadatas"][0]
                }
        except Exception as e:
            print(f"Error getting report: {e}")
            
        return None
        
    def delete_report(self, report_id: str) -> bool:
        """
        Delete a report from the store.
        
        Args:
            report_id: Report identifier
            
        Returns:
            True if deleted, False otherwise
        """
        if self._collection is None:
            return False
            
        try:
            self._collection.delete(ids=[report_id])
            return True
        except Exception as e:
            print(f"Error deleting report: {e}")
            return False
            
    def get_all_reports(self) -> List[Dict[str, Any]]:
        """
        Get all reports in the store.
        
        Returns:
            List of all report data
        """
        if self._collection is None:
            return []
            
        try:
            results = self._collection.get(include=["metadatas", "documents"])
            reports = []
            for i, id in enumerate(results["ids"]):
                reports.append({
                    "id": id,
                    "document": results["documents"][i],
                    "metadata": results["metadatas"][i]
                })
            return reports
        except Exception as e:
            print(f"Error getting all reports: {e}")
            return []
            
    def count(self) -> int:
        """
        Get the number of reports in the store.
        
        Returns:
            Number of reports
        """
        if self._collection is None:
            return 0
        return self._collection.count()
        
    @property
    def collection_name(self) -> str:
        """Return the collection name."""
        return self.collection_name
        
    def close(self) -> None:
        """Close the ChromaDB client."""
        if self._client is not None:
            self._client = None
            self._collection = None
            print("Vector store closed.")
