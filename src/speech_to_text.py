"""
Speech-to-Text Module
Uses Vosk for offline speech recognition.
"""

import json
import threading
from pathlib import Path
from typing import Callable, List, Optional, Tuple
import numpy as np
import vosk
from config import Config


class SpeechToText:
    """
    Offline speech recognition using Vosk.
    
    Provides real-time speech-to-text conversion for voice commands.
    Optimized for Raspberry Pi with small model footprint.
    """
    
    def __init__(self, config: Config):
        """
        Initialize the speech-to-text engine.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.model_path = config.vosk_model_path
        
        self._model: Optional[vosk.Model] = None
        self._recognizer: Optional[vosk.KaldiRecognizer] = None
        self._is_running = False
        self._lock = threading.Lock()
        
        # Callbacks for partial and final results
        self._partial_callback: Optional[Callable[[str], None]] = None
        self._final_callback: Optional[Callable[[str], None]] = None
        
    def start(self) -> bool:
        """
        Start the speech recognition engine.
        
        Returns:
            True if started successfully, False otherwise
        """
        if self._is_running:
            return True
            
        try:
            # Load Vosk model
            model_path = Path(self.model_path)
            if not model_path.exists():
                print(f"Vosk model not found at: {model_path}")
                print("Please download the model using: python scripts/download_models.py")
                return False
                
            print(f"Loading Vosk model from: {model_path}")
            self._model = vosk.Model(str(model_path))
            
            # Create recognizer with sample rate
            self._recognizer = vosk.KaldiRecognizer(self._model, self.config.sample_rate)
            self._recognizer.SetWords(True)  # Enable word timestamps
            
            self._is_running = True
            print("Speech-to-text engine started.")
            return True
            
        except Exception as e:
            print(f"Failed to initialize speech-to-text: {e}")
            return False
            
    def stop(self) -> None:
        """Stop the speech recognition engine."""
        if not self._is_running:
            return
            
        self._is_running = False
        self._recognizer = None
        self._model = None
        print("Speech-to-text engine stopped.")
        
    def process_audio(self, audio_data: np.ndarray) -> Tuple[bool, str]:
        """
        Process an audio chunk for speech recognition.
        
        Args:
            audio_data: Audio data as numpy array (16-bit PCM)
            
        Returns:
            Tuple of (is_final: bool, text: str)
        """
        if not self._is_running or self._recognizer is None:
            return False, ""
            
        try:
            # Ensure audio data is in the correct format
            if audio_data.dtype != np.int16:
                audio_data = audio_data.astype(np.int16)
                
            # Convert to bytes
            audio_bytes = audio_data.tobytes()
            
            # Process audio
            if self._recognizer.AcceptWaveform(audio_bytes):
                # Final result
                result = json.loads(self._recognizer.Result())
                text = result.get('text', '')
                
                if text and self._final_callback:
                    self._final_callback(text)
                    
                return True, text
            else:
                # Partial result
                partial_result = json.loads(self._recognizer.PartialResult())
                text = partial_result.get('partial', '')
                
                if text and self._partial_callback:
                    self._partial_callback(text)
                    
                return False, text
                
        except Exception as e:
            print(f"Error processing audio for speech recognition: {e}")
            return False, ""
            
    def reset(self) -> None:
        """Reset the recognizer state for a new utterance."""
        if self._recognizer is not None:
            self._recognizer.Reset()
            
    def set_partial_callback(self, callback: Callable[[str], None]) -> None:
        """
        Set callback for partial recognition results.
        
        Args:
            callback: Function to call with partial text
        """
        self._partial_callback = callback
        
    def set_final_callback(self, callback: Callable[[str], None]) -> None:
        """
        Set callback for final recognition results.
        
        Args:
            callback: Function to call with final text
        """
        self._final_callback = callback
        
    def transcribe_full_audio(self, audio_data: np.ndarray) -> str:
        """
        Transcribe a complete audio file/buffer.
        
        Args:
            audio_data: Complete audio data as numpy array
            
        Returns:
            Transcribed text
        """
        if self._model is None:
            return ""
            
        try:
            recognizer = vosk.KaldiRecognizer(self._model, self.config.sample_rate)
            
            # Process in chunks
            chunk_size = 4000
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i + chunk_size]
                if chunk.dtype != np.int16:
                    chunk = chunk.astype(np.int16)
                recognizer.AcceptWaveform(chunk.tobytes())
                
            result = json.loads(recognizer.FinalResult())
            return result.get('text', '')
            
        except Exception as e:
            print(f"Error transcribing audio: {e}")
            return ""
            
    @property
    def is_running(self) -> bool:
        """Check if the engine is running."""
        return self._is_running
        
    @property
    def sample_rate(self) -> int:
        """Return the required sample rate."""
        return self.config.sample_rate
