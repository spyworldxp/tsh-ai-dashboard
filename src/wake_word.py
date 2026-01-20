"""
Wake Word Detection Module
Uses Picovoice Porcupine for efficient wake word detection on Raspberry Pi.
"""

from pathlib import Path
from typing import Callable, Optional
import numpy as np
import pvporcupine
from config import Config


class WakeWordDetector:
    """
    Detects wake words using Picovoice Porcupine.
    
    Lightweight wake word detection optimized for Raspberry Pi.
    Default wake word: "Hey Navigator"
    """
    
    def __init__(self, config: Config, 
                 wake_word_callback: Optional[Callable[[], None]] = None):
        """
        Initialize the wake word detector.
        
        Args:
            config: Configuration object
            wake_word_callback: Function to call when wake word is detected
        """
        self.config = config
        self.wake_word_callback = wake_word_callback
        
        self._porcupine: Optional[pvporcupine.Porcupine] = None
        self._is_running = False
        self._model_path = config.wake_word_model_path
        self._sensitivity = config.wake_word_sensitivity
        
    def start(self) -> bool:
        """
        Start the wake word detector.
        
        Returns:
            True if started successfully, False otherwise
        """
        if self._is_running:
            return True
            
        try:
            # Get the library path for Porcupine parameters
            lib_path = Path(__file__).parent.parent / 'lib' / 'porcupine_params.pv'
            
            # Try to use built-in keyword detection
            # Porcupine provides pre-built keywords
            keywords = ['hey navigator', 'computer', 'alexa']
            
            self._porcupine = pvporcupine.create(
                keywords=keywords,
                sensitivities=[self._sensitivity] * len(keywords)
            )
            
            self._is_running = True
            print(f"Wake word detector started. Listening for: {', '.join(keywords)}")
            return True
            
        except Exception as e:
            print(f"Failed to initialize wake word detector: {e}")
            # Fall back to a simple keyword detector
            try:
                # Try with default wake word
                self._porcupine = pvporcupine.create(
                    keyword='hey navigator',
                    sensitivity=self._sensitivity
                )
                self._is_running = True
                print("Wake word detector started. Listening for: 'hey navigator'")
                return True
            except Exception as e2:
                print(f"Failed to initialize wake word detector (fallback): {e2}")
                return False
                
    def stop(self) -> None:
        """Stop the wake word detector."""
        if not self._is_running:
            return
            
        if self._porcupine is not None:
            self._porcupine.delete()
            self._porcupine = None
            
        self._is_running = False
        print("Wake word detector stopped.")
        
    def process_audio(self, audio_data: np.ndarray) -> bool:
        """
        Process an audio chunk for wake word detection.
        
        Args:
            audio_data: Audio data as numpy array (16-bit PCM)
            
        Returns:
            True if wake word detected, False otherwise
        """
        if not self._is_running or self._porcupine is None:
            return False
            
        try:
            # Ensure audio data is in the correct format
            if audio_data.dtype != np.int16:
                audio_data = audio_data.astype(np.int16)
                
            # Process the audio frame
            result = self._porcupine.process(audio_data)
            
            if result >= 0:
                # Wake word detected
                if self.wake_word_callback:
                    self.wake_word_callback()
                return True
                
        except Exception as e:
            print(f"Error processing audio for wake word: {e}")
            
        return False
        
    @property
    def sample_rate(self) -> int:
        """Return the required sample rate for audio input."""
        return 16000  # Porcupine requires 16kHz
        
    @property
    def frame_length(self) -> int:
        """Return the number of samples per frame."""
        return 512  # Porcupine frame length
        
    def get_required_samples(self) -> int:
        """
        Get the number of samples needed for one detection frame.
        
        Returns:
            Number of samples
        """
        return self.frame_length
        
    @property
    def is_running(self) -> bool:
        """Check if the detector is running."""
        return self._is_running
