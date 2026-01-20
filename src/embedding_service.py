"""
Embedding Service Module
Uses Sentence-Transformers for generating text embeddings.
"""

import logging
from pathlib import Path
from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from config import Config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Generates text embeddings using Sentence-Transformers.
    
    Provides semantic embeddings for report names and voice commands
    to enable similarity-based matching.
    """
    
    def __init__(self, config: Config):
        """
        Initialize the embedding service.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.model_name = config.embedding_model_name
        self.device = config.embedding_device
        
        self._model: Optional[SentenceTransformer] = None
        
    def load_model(self) -> bool:
        """
        Load the sentence transformer model.
        
        Returns:
            True if model loaded successfully, False otherwise
        """
        if self._model is not None:
            return True
            
        try:
            print(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device
            )
            print(f"Embedding model loaded. Dimension: {self.get_embedding_dimension()}")
            return True
            
        except Exception as e:
            print(f"Failed to load embedding model: {e}")
            return False
            
    def unload_model(self) -> None:
        """Unload the model to free memory."""
        self._model = None
        
    def encode(self, text: str) -> Optional[np.ndarray]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to encode
            
        Returns:
            Embedding vector or None if failed
        """
        if self._model is None:
            if not self.load_model():
                return None
                
        try:
            embedding = self._model.encode(text, normalize_embeddings=True)
            return embedding
            
        except Exception as e:
            print(f"Error encoding text: {e}")
            return None
            
    def encode_batch(self, texts: List[str]) -> Optional[np.ndarray]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of texts to encode
            
        Returns:
            Embedding matrix or None if failed
        """
        if self._model is None:
            if not self.load_model():
                return None
                
        try:
            embeddings = self._model.encode(texts, normalize_embeddings=True)
            return embeddings
            
        except Exception as e:
            print(f"Error encoding batch: {e}")
            return None
            
    def encode_query(self, text: str) -> Optional[np.ndarray]:
        """
        Generate embedding for a voice query.
        
        This is the same as encode but provides semantic clarity.
        
        Args:
            text: Query text to encode
            
        Returns:
            Embedding vector or None if failed
        """
        return self.encode(text)
        
    def get_embedding_dimension(self) -> Optional[int]:
        """
        Get the dimension of the embedding vectors.
        
        Returns:
            Embedding dimension or None if model not loaded
        """
        if self._model is None:
            if not self.load_model():
                return None
                
        return self._model.get_sentence_embedding_dimension()
        
    def similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (0 to 1)
        """
        # Normalized embeddings, so dot product equals cosine similarity
        return float(np.dot(embedding1, embedding2))
        
    def similarities_to_database(self, query_embedding: np.ndarray, 
                                  database_embeddings: np.ndarray) -> np.ndarray:
        """
        Calculate similarities between a query and database embeddings.
        
        Args:
            query_embedding: Query embedding vector
            database_embeddings: Matrix of database embeddings
            
        Returns:
            Array of similarity scores
        """
        # Since embeddings are normalized, use dot product
        return np.dot(database_embeddings, query_embedding)
        
    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model is not None
        
    @property
    def model_name(self) -> str:
        """Return the model name."""
        return self._model or self.model_name
