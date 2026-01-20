"""
Command Matcher Module
Uses semantic search to match voice commands to report names.
"""
import re
from dataclasses import dataclass
from typing import Optional
import numpy as np
from config import Config
from embedding_service import EmbeddingService
from vector_store import VectorStore, Report


@dataclass
class MatchResult:
    """Result of a command matching operation."""
    success: bool
    report: Optional[Report]
    confidence: float
    transcript: str
    message: str


class CommandMatcher:
    """
    Matches voice commands to reports using semantic search.
    
    Converts transcribed text to embeddings and searches the vector store
    for the best matching report.
    """
    
    def __init__(self, config: Config, embedding_service: EmbeddingService, 
                 vector_store: VectorStore):
        """
        Initialize the command matcher.
        
        Args:
            config: Configuration object
            embedding_service: Embedding service for generating vectors
            vector_store: Vector store for similarity search
        """
        self.config = config
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.min_confidence = config.min_confidence
        
    def match(self, transcript: str) -> MatchResult:
        """
        Match a transcribed command to a report.
        
        Args:
            transcript: Transcribed text from speech recognition
            
        Returns:
            MatchResult with match details
        """
        # Clean and preprocess the transcript
        cleaned_text = self._preprocess_text(transcript)
        
        if not cleaned_text:
            return MatchResult(
                success=False,
                report=None,
                confidence=0.0,
                transcript=transcript,
                message="Empty transcript after preprocessing"
            )
            
        # Generate embedding for the query
        query_embedding = self.embedding_service.encode_query(cleaned_text)
        
        if query_embedding is None:
            return MatchResult(
                success=False,
                report=None,
                confidence=0.0,
                transcript=transcript,
                message="Failed to generate embedding for query"
            )
            
        # Search the vector store
        results = self.vector_store.search(query_embedding.tolist(), n_results=1)
        
        if not results or not results.get('ids') or len(results['ids'][0]) == 0:
            return MatchResult(
                success=False,
                report=None,
                confidence=0.0,
                transcript=transcript,
                message="No reports found in the database"
            )
            
        # Get the best match
        best_idx = 0
        metadata = results['metadatas'][0][best_idx]
        document = results['documents'][0][best_idx]
        distance = results['distances'][0][best_idx]
        
        # Convert distance to confidence (ChromaDB uses cosine distance)
        # For normalized embeddings: confidence = 1 - distance
        confidence = 1.0 - distance if distance <= 1.0 else 0.0
        
        # Create report from metadata
        report = Report(
            id=results['ids'][0][best_idx],
            name=metadata['name'],
            url=metadata['url'],
            description=metadata.get('description', '')
        )
        
        # Check if confidence meets threshold
        if confidence < self.min_confidence:
            return MatchResult(
                success=False,
                report=report,
                confidence=confidence,
                transcript=transcript,
                message=f"Confidence {confidence:.2f} below threshold {self.min_confidence:.2f}"
            )
            
        return MatchResult(
            success=True,
            report=report,
            confidence=confidence,
            transcript=transcript,
            message=f"Matched to '{report.name}' with confidence {confidence:.2f}"
        )
        
    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess transcribed text for better matching.
        
        Args:
            text: Raw transcript
            
        Returns:
            Preprocessed text
        """
        if not text:
            return ""
            
        # Convert to lowercase
        text = text.lower().strip()
        
        # Remove filler words that don't add semantic meaning
        filler_words = [
            'um', 'uh', 'ah', 'er', 'like', 'you know', 'i want', 
            'i need', 'can you', 'would you', 'please', 'get me',
            'show me', 'open', 'go to', 'navigate to'
        ]
        
        # Remove filler words
        for filler in filler_words:
            text = text.replace(filler, '')
            
        # Clean up extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove punctuation that doesn't affect meaning
        text = re.sub(r'[^\w\s]', '', text)
        
        return text.strip()
        
    def get_best_match_info(self, transcript: str) -> Optional[dict]:
        """
        Get detailed information about the best match.
        
        Args:
            transcript: Transcribed text
            
        Returns:
            Dictionary with match info or None if no match
        """
        result = self.match(transcript)
        
        if result.success and result.report:
            return {
                'report_name': result.report.name,
                'report_url': result.report.url,
                'confidence': result.confidence,
                'transcript': result.transcript
            }
            
        return None
        
    def is_command_related(self, transcript: str) -> bool:
        """
        Check if the transcript appears to be a command for reports.
        
        Args:
            transcript: Transcribed text
            
        Returns:
            True if likely a command, False otherwise
        """
        if not transcript or len(transcript) < 3:
            return False
            
        # Check for common report-related keywords
        keywords = [
            'report', 'show', 'open', 'display', 'view', 'find',
            'daily', 'weekly', 'monthly', 'quarterly', 'annual',
            'sales', 'yield', 'production', 'inventory', 'financial',
            'summary', 'analytics', 'dashboard', 'statistics'
        ]
        
        text_lower = transcript.lower()
        keyword_count = sum(1 for kw in keywords if kw in text_lower)
        
        # If at least one keyword found, likely a command
        return keyword_count >= 1
        
    @property
    def threshold(self) -> float:
        """Return the minimum confidence threshold."""
        return self.min_confidence
        
    @threshold.setter
    def threshold(self, value: float) -> None:
        """Set the minimum confidence threshold."""
        self.min_confidence = max(0.0, min(1.0, value))
