"""
Download Models Script
Downloads required offline models for the voice navigator.
"""
import os
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path
import argparse


# Model URLs
VOSK_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
PORCUPINE_KEYWORD_URL = "https://github.com/Picovoice/porcupine/raw/master/resources/keyword_files/pc/hey-navigator_en_mac_v3_0_0.pvn"

# Paths
PROJECT_ROOT = Path(__file__).parent
MODELS_DIR = PROJECT_ROOT / "models"
VOSK_DIR = MODELS_DIR / "vosk"
PORCUPINE_DIR = MODELS_DIR / "porcupine"


def download_file(url: str, dest_path: Path, desc: str) -> bool:
    """
    Download a file from URL.
    
    Args:
        url: URL to download
        dest_path: Destination path
        desc: Description for progress
        
    Returns:
        True if successful, False otherwise
    """
    try:
        print(f"Downloading {desc}...")
        print(f"URL: {url}")
        print(f"Destination: {dest_path}")
        
        # Create parent directories
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Download with progress
        def progress_hook(block_num, block_size, total_size):
            percent = min(100, block_num * block_size * 100 // total_size)
            print(f"\r  Progress: {percent}%", end="", flush=True)
        
        urllib.request.urlretrieve(url, dest_path, progress_hook)
        print("\n  Download complete!")
        return True
        
    except Exception as e:
        print(f"\nError downloading {desc}: {e}")
        return False


def download_vosk_model() -> bool:
    """Download and extract Vosk speech recognition model."""
    print("\n" + "=" * 50)
    print("Downloading Vosk Model")
    print("=" * 50)
    
    # Create directory
    VOSK_DIR.mkdir(parents=True, exist_ok=True)
    
    zip_path = VOSK_DIR / "vosk-model-small-en-us-0.15.zip"
    
    # Download
    if not download_file(VOSK_MODEL_URL, zip_path, "Vosk model"):
        return False
    
    # Extract
    print("\nExtracting Vosk model...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(MODELS_DIR)
        
        # Rename extracted folder to vosk
        extracted_folder = MODELS_DIR / "vosk-model-small-en-us-0.15"
        if extracted_folder.exists():
            # Move contents to vosk directory
            for item in extracted_folder.iterdir():
                shutil.move(str(item), str(VOSK_DIR / item.name))
            shutil.rmtree(str(extracted_folder))
        
        # Remove zip file
        zip_path.unlink()
        
        print("Vosk model installed successfully!")
        return True
        
    except Exception as e:
        print(f"Error extracting Vosk model: {e}")
        return False


def download_porcupine_keyword() -> bool:
    """Download Porcupine wake word keyword file."""
    print("\n" + "=" * 50)
    print("Downloading Porcupine Wake Word")
    print("=" * 50)
    
    # Create directory
    PORCUPINE_DIR.mkdir(parents=True, exist_ok=True)
    
    keyword_path = PORCUPINE_DIR / "hey-navigator_en_mac_v3_0_0.pvn"
    
    return download_file(PORCUPINE_KEYWORD_URL, keyword_path, "Porcupine wake word")


def verify_installation() -> bool:
    """Verify that all models are installed correctly."""
    print("\n" + "=" * 50)
    print("Verifying Installation")
    print("=" * 50)
    
    all_good = True
    
    # Check Vosk model
    vosk_check_files = ["vosk-model-small-en-us-0.15/am/final.mdl"]
    print("\nChecking Vosk model...")
    for check_file in vosk_check_files:
        full_path = VOSK_DIR / check_file
        if full_path.exists():
            print(f"  [OK] {check_file}")
        else:
            print(f"  [MISSING] {check_file}")
            all_good = False
    
    # Check Porcupine keyword
    print("\nChecking Porcupine wake word...")
    keyword_file = PORCUPINE_DIR / "hey-navigator_en_mac_v3_0_0.pvn"
    if keyword_file.exists():
        print(f"  [OK] hey-navigator_en_mac_v3_0_0.pvn")
    else:
        print(f"  [MISSING] hey-navigator_en_mac_v3_0_0.pvn")
        all_good = False
    
    return all_good


def main():
    """Main function to download all models."""
    parser = argparse.ArgumentParser(
        description="Download offline models for Voice Report Navigator"
    )
    parser.add_argument(
        '--vosk-only',
        action='store_true',
        help='Download only Vosk model'
    )
    parser.add_argument(
        '--porcupine-only',
        action='store_true',
        help='Download only Porcupine wake word'
    )
    parser.add_argument(
        '--verify',
        action='store_true',
        help='Verify installation without downloading'
    )
    args = parser.parse_args()
    
    print("\n" + "=" * 50)
    print("Voice Report Navigator - Model Downloader")
    print("=" * 50)
    
    if args.verify:
        success = verify_installation()
        return 0 if success else 1
    
    success = True
    
    if not args.porcupine_only:
        success = download_vosk_model() and success
    
    if not args.vosk_only:
        success = download_porcupine_keyword() and success
    
    if success:
        print("\n" + "=" * 50)
        print("All models downloaded successfully!")
        print("=" * 50)
        
        # Verify installation
        verify_installation()
    else:
        print("\nSome downloads failed. Please try again.")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
