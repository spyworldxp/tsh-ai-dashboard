"""
Audio Input Module
Provides microphone capture functionality for the voice-controlled AI navigator.
"""

import threading
from typing import Callable, Optional
import numpy as np
import sounddevice as sd
from config import Config


class AudioInput:
    """
    Handles audio input from the microphone using sounddevice.
    
    Provides audio streams for both wake word detection and speech recognition.
    Uses a callback-based approach to process audio chunks in real-time.
    """
    
    def __init__(self, config: Config):
        """
        Initialize the audio input system.
        
        Args:
            config: Configuration object with audio settings
        """
        self.config = config
        self.sample_rate = config.voice.sample_rate
        self.chunk_size = config.voice.chunk_size
        
        self._stream: Optional[sd.InputStream] = None
        self._is_running = False
        self._callbacks: list[Callable[[np.ndarray], None]] = []
        self._lock = threading.Lock()
        
    def start(self) -> None:
        """Start the audio input stream."""
        if self._is_running:
            return
            
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype='int16',
            blocksize=self.chunk_size,
            callback=self._audio_callback,
            device=None  # Use default microphone
        )
        
        self._stream.start()
        self._is_running = True
        
    def stop(self) -> None:
        """Stop the audio input stream."""
        if not self._is_running:
            return
            
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            
        self._is_running = False
        
    def add_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        """
        Add a callback to process audio chunks.
        
        Args:
            callback: Function to call with audio data (numpy array)
        """
        with self._lock:
            self._callbacks.append(callback)
            
    def remove_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        """
        Remove a callback from the processing list.
        
        Args:
            callback: Function to remove from callbacks
        """
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)
                
    def _audio_callback(self, indata: np.ndarray, frames: int, 
                        time, status: sd.CallbackFlags) -> None:
        """
        Internal callback for processing audio data.
        
        Args:
            indata: Input audio data
            frames: Number of frames
            time: Timing information
            status: Callback flags
        """
        if status:
            print(f"Audio input status: {status}")
            
        with self._lock:
            for callback in self._callbacks:
                try:
                    callback(indata.copy())
                except Exception as e:
                    print(f"Error in audio callback: {e}")
                    
    def read_chunk(self) -> Optional[np.ndarray]:
        """
        Read a single chunk of audio data.
        
        Returns:
            Audio data as numpy array, or None if stream not running
        """
        if not self._is_running:
            return None
            
        # This method can be used for synchronous reading
        # if callbacks are not preferred
        return None
        
    @property
    def is_running(self) -> bool:
        """Check if the audio stream is running."""
        return self._is_running
        
    @property
    def channels(self) -> int:
        """Return the number of audio channels."""
        return 1
        
    @property
    def dtype(self) -> str:
        """Return the audio data type."""
        return 'int16'
