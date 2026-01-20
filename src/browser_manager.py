"""
Browser Manager Module
Handles opening URLs in the default system browser.
"""
import logging
import platform
import subprocess
import webbrowser
from typing import Optional
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BrowserError(Exception):
    """Exception raised for browser-related errors."""
    pass


class Browser(Enum):
    """Supported browsers."""
    CHROME = "chrome"
    FIREFOX = "firefox"
    EDGE = "edge"
    SAFARI = "safari"
    DEFAULT = "default"


class BrowserManager:
    """
    Manages browser operations for opening report URLs.
    
    Supports cross-platform browser opening with fallback options.
    """
    
    def __init__(self, prefer_browser: Browser = Browser.DEFAULT):
        """
        Initialize the browser manager.
        
        Args:
            prefer_browser: Preferred browser to use
        """
        self.prefer_browser = prefer_browser
        
    def open_url(self, url: str, new_tab: bool = True) -> bool:
        """
        Open a URL in the browser.
        
        Args:
            url: URL to open
            new_tab: Open in new tab if possible
            
        Returns:
            True if successful, False otherwise
        """
        if not url:
            logger.error("No URL provided")
            return False
            
        # Validate URL
        if not self._is_valid_url(url):
            logger.error(f"Invalid URL: {url}")
            return False
            
        try:
            # Try preferred browser first
            if self.prefer_browser != Browser.DEFAULT:
                success = self._open_with_browser(url, self.prefer_browser, new_tab)
                if success:
                    logger.info(f"Opened {url} in {self.prefer_browser.value}")
                    return True
                    
            # Use webbrowser module
            if new_tab:
                # Try to open in new tab
                browser = webbrowser.get()
                if hasattr(browser, 'open'):
                    browser.open(url, new=2)  # new=2 means new tab if possible
                    logger.info(f"Opened {url} in browser")
                    return True
            else:
                webbrowser.open(url)
                logger.info(f"Opened {url}")
                return True
                
        except webbrowser.Error as e:
            logger.warning(f"Webbrowser module failed: {e}")
            
        # Try platform-specific methods
        return self._open_platform_specific(url)
        
    def open_report(self, report_name: str, report_url: str) -> bool:
        """
        Open a report by name and URL.
        
        Args:
            report_name: Name of the report (for logging)
            report_url: URL of the report
            
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"Opening report: {report_name}")
        return self.open_url(report_url)
        
    def _open_with_browser(self, url: str, browser: Browser, 
                           new_tab: bool = True) -> bool:
        """
        Open URL with a specific browser.
        
        Args:
            url: URL to open
            browser: Browser to use
            new_tab: Open in new tab
            
        Returns:
            True if successful, False otherwise
        """
        browser_commands = {
            Browser.CHROME: self._get_chrome_command(),
            Browser.FIREFOX: ['firefox', '-new-tab'],
            Browser.EDGE: self._get_edge_command(),
            Browser.SAFARI: ['safari']
        }
        
        command_template = browser_commands.get(browser)
        if not command_template:
            return False
            
        try:
            if platform.system() == 'Windows':
                return self._open_windows(url, browser, new_tab)
            elif platform.system() == 'Darwin':
                return self._open_macos(url, browser, new_tab)
            else:
                return self._open_linux(url, browser, command_template, new_tab)
                
        except Exception as e:
            logger.error(f"Failed to open {url} in {browser.value}: {e}")
            return False
            
    def _open_windows(self, url: str, browser: Browser, 
                      new_tab: bool) -> bool:
        """Open URL on Windows."""
        try:
            if browser == Browser.CHROME:
                chrome_path = self._get_chrome_path()
                if chrome_path:
                    cmd = [chrome_path]
                    if new_tab:
                        cmd.append('--new-tab')
                    cmd.append(url)
                    subprocess.Popen(cmd, shell=True)
                    return True
                    
            elif browser == Browser.EDGE:
                edge_path = self._get_edge_path()
                if edge_path:
                    cmd = [edge_path]
                    if new_tab:
                        cmd.append('--new-tab')
                    cmd.append(url)
                    subprocess.Popen(cmd, shell=True)
                    return True
                    
        except Exception as e:
            logger.error(f"Windows browser open failed: {e}")
            
        return False
        
    def _open_macos(self, url: str, browser: Browser, 
                    new_tab: bool) -> bool:
        """Open URL on macOS."""
        try:
            if browser == Browser.SAFARI:
                subprocess.run(['open', '-a', 'Safari', url])
                return True
            elif browser == Browser.CHROME:
                subprocess.run(['open', '-a', 'Google Chrome', url])
                return True
            elif browser == Browser.FIREFOX:
                subprocess.run(['open', '-a', 'Firefox', url])
                return True
                
        except Exception as e:
            logger.error(f"macOS browser open failed: {e}")
            
        return False
        
    def _open_linux(self, url: str, browser: Browser, 
                    command_template: list, new_tab: bool) -> bool:
        """Open URL on Linux."""
        try:
            cmd = command_template.copy()
            if new_tab and '--new-tab' in cmd:
                cmd.remove('--new-tab')
            cmd.append(url)
            
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, 
                           stderr=subprocess.DEVNULL)
            return True
            
        except Exception as e:
            logger.error(f"Linux browser open failed: {e}")
            
        return False
        
    def _open_platform_specific(self, url: str) -> bool:
        """Try platform-specific methods to open URL."""
        system = platform.system()
        
        if system == 'Windows':
            return self._open_windows_default(url)
        elif system == 'Darwin':
            return self._open_macos_default(url)
        else:
            return self._open_linux_default(url)
            
    def _open_windows_default(self, url: str) -> bool:
        """Open URL using Windows default method."""
        try:
            # Try using os.startfile on Windows
            import os
            os.startfile(url)
            return True
        except Exception:
            pass
            
        # Try PowerShell
        try:
            subprocess.run(['powershell', '-Command', 
                          f'Start-Process "{url}"'], capture_output=True)
            return True
        except Exception:
            pass
            
        return False
        
    def _open_macos_default(self, url: str) -> bool:
        """Open URL using macOS default method."""
        try:
            subprocess.run(['open', url], capture_output=True)
            return True
        except Exception:
            pass
            
        return False
        
    def _open_linux_default(self, url: str) -> bool:
        """Open URL using Linux default method."""
        try:
            # Try xdg-open
            subprocess.run(['xdg-open', url], capture_output=True)
            return True
        except Exception:
            pass
            
        # Try gnome-open, kde-open, etc.
        for cmd in ['gnome-open', 'kde-open', 'exo-open']:
            try:
                subprocess.run([cmd, url], capture_output=True)
                return True
            except Exception:
                continue
                
        return False
        
    def _is_valid_url(self, url: str) -> bool:
        """Check if the URL is valid."""
        if not url:
            return False
            
        # Basic URL validation
        valid_prefixes = ['http://', 'https://', 'ftp://', 'file://']
        return any(url.lower().startswith(prefix) for prefix in valid_prefixes)
        
    def _get_chrome_path(self) -> Optional[str]:
        """Get Chrome executable path."""
        if platform.system() == 'Windows':
            chrome_paths = [
                r'C:\Program Files\Google\Chrome\Application\chrome.exe',
                r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe'
            ]
            for path in chrome_paths:
                if os.path.exists(path):
                    return path
                    
        return None
        
    def _get_edge_path(self) -> Optional[str]:
        """Get Edge executable path."""
        if platform.system() == 'Windows':
            edge_paths = [
                r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
                r'C:\Program Files\Microsoft\Edge\Application\msedge.exe'
            ]
            for path in edge_paths:
                if os.path.exists(path):
                    return path
                    
        return None
        
    def _get_chrome_command(self) -> list:
        """Get Chrome command for subprocess."""
        return ['google-chrome', '--new-tab']
        
    def _get_edge_command(self) -> list:
        """Get Edge command for subprocess."""
        return ['microsoft-edge']
        
    def get_browser_info(self) -> dict:
        """Get information about available browsers."""
        info = {
            'platform': platform.system(),
            'default_browser': webbrowser.get().name if webbrowser.get() else None,
            'prefer_browser': self.prefer_browser.value,
            'available_browsers': []
        }
        
        # Check for specific browsers
        if platform.system() == 'Windows':
            if self._get_chrome_path():
                info['available_browsers'].append('chrome')
            if self._get_edge_path():
                info['available_browsers'].append('edge')
        elif platform.system() == 'Darwin':
            try:
                subprocess.run(['which', 'google-chrome'], capture_output=True)
                info['available_browsers'].append('chrome')
            except Exception:
                pass
                
        return info
