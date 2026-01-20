"""
Main Application Module
Orchestrates the voice-controlled AI report navigator.
"""
import json
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Optional
from enum import Enum
from config import Config
from audio_input import AudioInput
from wake_word import WakeWordDetector
from speech_to_text import SpeechToText
from embedding_service import EmbeddingService
from vector_store import VectorStore, Report
from command_matcher import CommandMatcher, MatchResult
from browser_manager import BrowserManager
from feedback import Feedback


class ApplicationState(Enum):
    """Application state enum."""
    INITIALIZING = "initializing"
    LISTENING = "listening"
    PROCESSING = "processing"
    NAVIGATING = "navigating"
    ERROR = "error"
    SHUTTING_DOWN = "shutting_down"


class VoiceNavigator:
    """
    Main application class for the voice-controlled AI report navigator.
    
    Coordinates all components:
    - Wake word detection
    - Speech recognition
    - Semantic matching
    - Browser navigation
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the voice navigator.
        
        Args:
            config_path: Path to config.yaml file
        """
        self.config = Config(config_path)
        self.state = ApplicationState.INITIALIZING
        self._running = False
        self._shutdown_event = threading.Event()
        
        # Initialize components
        self.feedback = Feedback()
        self.browser_manager = BrowserManager()
        self.audio_input = AudioInput(self.config)
        self.embedding_service = EmbeddingService(self.config)
        self.vector_store = VectorStore(self.config)
        self.command_matcher = CommandMatcher(
            self.config, self.embedding_service, self.vector_store
        )
        self.speech_to_text = SpeechToText(self.config)
        
        # Wake word detector (optional)
        self.wake_word_detector: Optional[WakeWordDetector] = None
        if self.config.wake_word_enabled:
            self.wake_word_detector = WakeWordDetector(self.config)
        
        # State tracking
        self._wake_word_detected = False
        self._current_transcript = ""
        self._is_listening_for_command = False
        
    def initialize(self) -> bool:
        """
        Initialize all components.
        
        Returns:
            True if all components initialized successfully
        """
        self.state = ApplicationState.INITIALIZING
        self.feedback.status_indicator('idle')
        
        # Initialize vector store
        print("Initializing vector store...")
        if not self.vector_store.initialize():
            self.feedback.error("Failed to initialize vector store")
            return False
            
        # Load embedding model
        print("Loading embedding model...")
        if not self.embedding_service.load_model():
            self.feedback.error("Failed to load embedding model")
            return False
            
        # Initialize speech-to-text
        print("Initializing speech-to-text...")
        if not self.speech_to_text.start():
            self.feedback.error("Failed to initialize speech-to-text")
            return False
            
        # Initialize wake word detector
        if self.wake_word_detector is not None:
            print("Initializing wake word detector...")
            if not self.wake_word_detector.start():
                self.feedback.warning("Wake word detector not available, using continuous listening")
                self.wake_word_detector = None
                
        # Start audio input
        print("Starting audio input...")
        self.audio_input.start()
        
        # Load reports from JSON file
        self._load_reports()
        
        print("Initialization complete!")
        return True
        
    def start(self) -> None:
        """Start the main application loop."""
        if not self.initialize():
            self.feedback.error("Initialization failed")
            self.state = ApplicationState.ERROR
            return
            
        self._running = True
        self.state = ApplicationState.LISTENING
        
        # Set up signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)
        
        # Start feedback
        self.feedback.startup("Voice Report Navigator")
        
        # Main processing loop
        self._main_loop()
        
    def stop(self) -> None:
        """Stop the application."""
        self._running = False
        self.state = ApplicationState.SHUTTING_DOWN
        self._shutdown_event.set()
        
    def _handle_shutdown(self, signum, frame) -> None:
        """Handle shutdown signals."""
        print("\nShutdown signal received...")
        self.stop()
        
    def _main_loop(self) -> None:
        """Main application loop."""
        # Set up callbacks
        self.audio_input.add_callback(self._audio_callback)
        
        if self.wake_word_detector:
            self.wake_word_detector.wake_word_callback = self._on_wake_word
        else:
            # Continuous listening mode
            self._is_listening_for_command = True
            self.feedback.listening_started()
            
        while self._running:
            time.sleep(0.1)
            
        # Cleanup
        self._cleanup()
        
    def _audio_callback(self, audio_data) -> None:
        """
        Process incoming audio data.
        
        Args:
            audio_data: Audio chunk from microphone
        """
        if not self._running:
            return
            
        # Check for wake word first
        if self.wake_word_detector and not self._is_listening_for_command:
            if self.wake_word_detector.process_audio(audio_data.flatten()):
                return  # Wake word detected, callback handled separately
                
        # Process speech for command
        if self._is_listening_for_command:
            is_final, text = self.speech_to_text.process_audio(audio_data.flatten())
            
            if text:
                self._current_transcript = text
                
                if is_final and text.strip():
                    # Command complete, process it
                    self._process_command(text)
                elif not is_final:
                    # Partial result, could show feedback
                    pass
                    
    def _on_wake_word(self) -> None:
        """Handle wake word detection."""
        self._wake_word_detected = True
        self._is_listening_for_command = True
        
        # Reset speech recognizer for new command
        self.speech_to_text.reset()
        
        # Feedback
        self.feedback.wake_word_detected()
        self.feedback.status_indicator('listening')
        
    def _process_command(self, transcript: str) -> None:
        """
        Process a transcribed command.
        
        Args:
            transcript: Transcribed text from speech recognition
        """
        if not transcript or not transcript.strip():
            return
            
        # Clean up transcript
        transcript = transcript.strip()
        print(f"Command: {transcript}")
        
        # Check if it seems like a report command
        if not self.command_matcher.is_command_related(transcript):
            print(f"Not recognized as report command: {transcript}")
            self._is_listening_for_command = False
            self.feedback.status_indicator('listening')
            return
            
        # Match command to report
        self.state = ApplicationState.PROCESSING
        self.feedback.processing()
        self.feedback.status_indicator('processing')
        
        result = self.command_matcher.match(transcript)
        
        if result.success and result.report:
            # Navigate to report
            self.state = ApplicationState.NAVIGATING
            self.feedback.navigation_success(result.report.name)
            self.browser_manager.open_url(result.report.url)
        else:
            # No match or low confidence
            if result.confidence > 0:
                self.feedback.low_confidence(result.transcript, result.confidence)
            else:
                self.feedback.no_match_found(result.transcript)
                
        # Reset for next command
        self._is_listening_for_command = False
        self.state = ApplicationState.LISTENING
        self.feedback.status_indicator('listening')
        
    def _load_reports(self) -> None:
        """Load reports from JSON file and add to vector store."""
        reports_file = Path(self.config.reports_data_file)
        
        if not reports_file.exists():
            print(f"Reports file not found: {reports_file}")
            return
            
        try:
            with open(reports_file, 'r') as f:
                reports_data = json.load(f)
                
            reports = []
            for item in reports_data:
                report = Report(
                    id=item.get('id', item['name'].lower().replace(' ', '_')),
                    name=item['name'],
                    url=item['url'],
                    description=item.get('description', '')
                )
                reports.append(report)
                
            if not reports:
                print("No reports found in reports file")
                return
                
            # Generate embeddings for all reports
            report_names = [r.name for r in reports]
            embeddings = self.embedding_service.encode_batch(report_names)
            
            if embeddings is None:
                print("Failed to generate embeddings for reports")
                return
                
            # Add to vector store
            self.vector_store.clear()
            embeddings_list = [emb.tolist() for emb in embeddings]
            
            if self.vector_store.add_reports_batch(reports, embeddings_list):
                print(f"Loaded {len(reports)} reports into vector store")
            else:
                print("Failed to add reports to vector store")
                
        except Exception as e:
            print(f"Error loading reports: {e}")
            
    def _cleanup(self) -> None:
        """Clean up resources."""
        self.feedback.shutdown()
        self.feedback.status_indicator('idle')
        
        # Stop components
        self.audio_input.stop()
        self.speech_to_text.stop()
        
        if self.wake_word_detector:
            self.wake_word_detector.stop()
            
        # Close vector store
        self.vector_store.close()
        
        # Unload embedding model
        self.embedding_service.unload_model()
        
        self.feedback.console_message("Cleanup complete", "info")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Voice-controlled AI Report Navigator"
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to config.yaml file'
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress audio feedback'
    )
    args = parser.parse_args()
    
    # Create and start navigator
    navigator = VoiceNavigator(config_path=args.config)
    
    if args.quiet:
        navigator.feedback.set_quiet_mode(True)
        
    try:
        navigator.start()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Application error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
