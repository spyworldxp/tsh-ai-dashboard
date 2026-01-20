"""
Feedback Module
Provides audio and visual feedback for the voice navigator.
"""
import os
import sys
import threading
import time
from typing import Optional
import numpy as np
try:
    import sounddevice as sd
except ImportError:
    sd = None


class Feedback:
    """
    Provides audio and visual feedback to the user.
    
    Includes:
    - Audio beeps for wake word detection and navigation
    - Console status messages
    - Visual indicators (text-based)
    """
    
    def __init__(self, quiet_mode: bool = False):
        """
        Initialize the feedback system.
        
        Args:
            quiet_mode: If True, suppress audio feedback
        """
        self.quiet_mode = quiet_mode
        self._audio_lock = threading.Lock()
        
        # Audio settings
        self.sample_rate = 44100
        self._beep_frequencies = {
            'wake_word': (880, 0.1),      # High beep for wake word
            'listening': (660, 0.15),     # Medium beep for listening start
            'processing': (550, 0.1),     # Low beep for processing
            'success': (1000, 0.2),       # High-pitch success tone
            'error': (300, 0.3),          # Low-pitch error tone
            'navigate': (1200, 0.15)      # Double beep for navigation
        }
        
    def wake_word_detected(self) -> None:
        """Play wake word detection feedback."""
        self._play_tone('wake_word')
        self.console_message("Wake word detected! Listening for command...", "info")
        
    def listening_started(self) -> None:
        """Notify that the system is listening for commands."""
        self._play_tone('listening')
        self.console_message("Listening for your command...", "info")
        
    def processing(self) -> None:
        """Notify that the system is processing."""
        self._play_tone('processing')
        self.console_message("Processing...", "info")
        
    def navigation_success(self, report_name: str) -> None:
        """Notify successful navigation to a report."""
        self._play_tone('success')
        self._play_tone('navigate')
        self.console_message(f"Opening: {report_name}", "success")
        
    def no_match_found(self, transcript: str) -> None:
        """Notify that no matching report was found."""
        self._play_tone('error')
        self.console_message(f"No report found for: '{transcript}'", "warning")
        
    def low_confidence(self, transcript: str, confidence: float) -> None:
        """Notify low confidence match."""
        self._play_tone('error')
        self.console_message(
            f"Low confidence ({confidence:.2f}) for: '{transcript}'",
            "warning"
        )
        
    def error(self, message: str) -> None:
        """Notify an error occurred."""
        self._play_tone('error')
        self.console_message(f"Error: {message}", "error")
        
    def startup(self, system_name: str) -> None:
        """Notify system startup."""
        self.console_message(f"{system_name} started", "success")
        self.console_message("Say 'Hey Navigator' to activate", "info")
        
    def shutdown(self) -> None:
        """Notify system shutdown."""
        self._play_tone('error')
        self.console_message("Shutting down...", "info")
        
    def console_message(self, message: str, level: str = "info") -> None:
        """
        Display a console message with appropriate formatting.
        
        Args:
            message: Message to display
            level: Message level (info, success, warning, error)
        """
        # ANSI color codes
        colors = {
            'info': '\033[94m',      # Blue
            'success': '\033[92m',   # Green
            'warning': '\033[93m',   # Yellow
            'error': '\033[91m',     # Red
            'reset': '\033[0m'       # Reset
        }
        
        color = colors.get(level, colors['info'])
        reset = colors['reset']
        
        # Format based on platform
        if sys.platform == 'win32':
            # Windows doesn't support ANSI colors by default in all terminals
            prefix = {
                'info': '[INFO]',
                'success': '[OK]',
                'warning': '[WARN]',
                'error': '[ERROR]'
            }.get(level, '[INFO]')
            print(f"{prefix} {message}")
        else:
            print(f"{color}[{level.upper()}]{reset} {message}")
            
    def status_indicator(self, status: str) -> None:
        """
        Display a status indicator.
        
        Args:
            status: Current status (listening, processing, idle)
        """
        indicators = {
            'listening': ('[ LISTENING ]', '\033[92m'),   # Green
            'processing': ('[ PROCESSING ]', '\033[93m'), # Yellow
            'idle': ('[ IDLE ]', '\033[90m'),             # Gray
            'error': ('[ ERROR ]', '\033[91m')            # Red
        }
        
        indicator, color = indicators.get(status, indicators['idle'])
        reset = '\033[0m'
        
        if sys.platform == 'win32':
            print(indicator)
        else:
            print(f"{color}{indicator}{reset}")
            
    def _play_tone(self, tone_type: str) -> None:
        """
        Play an audio tone.
        
        Args:
            tone_type: Type of tone to play
        """
        if self.quiet_mode or sd is None:
            return
            
        tone = self._beep_frequencies.get(tone_type)
        if tone is None:
            return
            
        frequency, duration = tone
        
        try:
            with self._audio_lock:
                # Generate tone
                t = np.linspace(0, duration, int(self.sample_rate * duration), False)
                waveform = 0.5 * np.sin(2 * np.pi * frequency * t)
                
                # Add fade in/out to avoid clicking
                fade_samples = int(0.01 * self.sample_rate)  # 10ms fade
                if len(waveform) > 2 * fade_samples:
                    waveform[:fade_samples] *= np.linspace(0, 1, fade_samples)
                    waveform[-fade_samples:] *= np.linspace(1, 0, fade_samples)
                
                # Play tone
                sd.play(waveform.astype(np.float32), self.sample_rate)
                sd.wait()
                
        except Exception as e:
            # Silently ignore audio playback errors
            pass
            
    def play_beep(self, frequency: float = 440, duration: float = 0.1) -> None:
        """
        Play a simple beep.
        
        Args:
            frequency: Frequency in Hz
            duration: Duration in seconds
        """
        self._play_custom_tone(frequency, duration)
        
    def _play_custom_tone(self, frequency: float, duration: float) -> None:
        """Play a custom tone with specified frequency and duration."""
        if self.quiet_mode or sd is None:
            return
            
        try:
            with self._audio_lock:
                t = np.linspace(0, duration, int(self.sample_rate * duration), False)
                waveform = 0.3 * np.sin(2 * np.pi * frequency * t)
                
                fade_samples = int(0.01 * self.sample_rate)
                if len(waveform) > 2 * fade_samples:
                    waveform[:fade_samples] *= np.linspace(0, 1, fade_samples)
                    waveform[-fade_samples:] *= np.linspace(1, 0, fade_samples)
                
                sd.play(waveform.astype(np.float32), self.sample_rate)
                sd.wait()
                
        except Exception:
            pass
            
    def set_quiet_mode(self, enabled: bool) -> None:
        """
        Enable or disable quiet mode.
        
        Args:
            enabled: True to disable audio feedback
        """
        self.quiet_mode = enabled
