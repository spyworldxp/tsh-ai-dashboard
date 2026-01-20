# Offline Voice-Controlled AI Report Navigator

An offline voice-controlled AI system for Raspberry Pi that allows users to open reports by speaking their names. The system converts speech to text offline, uses embedding-based semantic search to match commands to stored report names, and automatically opens the corresponding report URL in a browser.

## Features

- **Fully Offline Operation** - No internet connection required after initial setup
- **Wake Word Detection** - Say "Hey Navigator" to activate (optional)
- **Speech Recognition** - Offline Vosk speech-to-text engine
- **Semantic Search** - Sentence-Transformers for intelligent matching
- **Vector Storage** - ChromaDB for fast similarity search
- **Automatic Navigation** - Opens reports directly in browser
- **Cross-Platform** - Works on Raspberry Pi, Linux, macOS, and Windows

## Architecture

```
User speaks command
       |
       v
Microphone -> Wake Word Detection (Porcupine)
                       |
                       v (wake word detected)
               Speech-to-Text (Vosk)
                       |
                       v
               Text Embedding (all-MiniLM-L6-v2)
                       |
                       v
               Vector Search (ChromaDB)
                       |
                       v
               Best Match Found
                       |
                       v
               Open URL in Browser
```

## Requirements

- Raspberry Pi 4 or 5 (1GB+ RAM recommended)
- Python 3.9 or higher
- Microphone
- Internet connection (only for initial setup)

## Installation

### 1. Clone and Install Dependencies

```bash
cd ai-voice-navigator
pip install -r requirements.txt
```

### 2. Download Offline Models

```bash
python scripts/download_models.py
```

This downloads:
- Vosk speech recognition model (~50MB)
- Porcupine wake word model (~2MB)

### 3. Configure Reports

Edit `data/reports.json` to add your report names and URLs:

```json
[
  {
    "id": "daily_yield_report",
    "name": "Daily Yield Report",
    "url": "https://reports.company.com/daily-yield",
    "description": "Daily production yield statistics"
  },
  {
    "id": "weekly_sales_summary",
    "name": "Weekly Sales Summary",
    "url": "https://reports.company.com/weekly-sales",
    "description": "Weekly sales performance overview"
  }
]
```

### 4. Run the Navigator

```bash
python src/main.py
```

## Usage

1. **With Wake Word (Default)**
   - Say "Hey Navigator" to activate
   - Wait for the confirmation beep
   - Speak your command (e.g., "show me the daily yield report")
   - The system opens the matching report in your browser

2. **Continuous Mode**
   - If wake word detection fails, the system runs in continuous listening mode
   - Just speak your command directly

3. **Quiet Mode**
   ```bash
   python src/main.py --quiet
   ```
   Disables audio feedback

## Configuration

Edit `config/config.yaml` to customize:

```yaml
voice:
  sample_rate: 16000
  chunk_size: 4000
  vosk_model_path: "./models/vosk"

wake_word:
  enabled: true
  model_path: "./models/porcupine/hey-navigator_en_mac_v3_0_0.pvn"
  sensitivity: 0.7

embedding:
  model_name: "all-MiniLM-L6-v2"
  device: "cpu"

database:
  chroma_path: "./data/chroma_db"
  collection_name: "reports"

matching:
  min_confidence: 0.7
```

### Configuration Options

| Setting | Description | Default |
|---------|-------------|---------|
| `sample_rate` | Audio sample rate (Hz) | 16000 |
| `chunk_size` | Audio chunk size | 4000 |
| `sensitivity` | Wake word sensitivity (0-1) | 0.7 |
| `min_confidence` | Match confidence threshold | 0.7 |

## Project Structure

```
ai-voice-navigator/
├── config/
│   └── config.yaml              # Configuration file
├── src/
│   ├── __init__.py
│   ├── audio_input.py           # Microphone capture
│   ├── wake_word.py             # Porcupine wake word
│   ├── speech_to_text.py        # Vosk STT wrapper
│   ├── embedding_service.py     # Sentence-Transformers
│   ├── vector_store.py          # ChromaDB management
│   ├── command_matcher.py       # Semantic matching
│   ├── browser_manager.py       # Browser opening
│   ├── feedback.py              # Audio/visual feedback
│   └── main.py                  # Main application
├── data/
│   ├── reports.json             # Report definitions
│   └── chroma_db/               # Vector database
├── models/
│   ├── vosk/                    # Vosk model files
│   └── porcupine/               # Porcupine wake word
├── scripts/
│   └── download_models.py       # Model downloader
├── requirements.txt
└── README.md
```

## Resource Usage

| Component | RAM | Storage |
|-----------|-----|---------|
| Vosk STT | ~100MB | ~50MB |
| Sentence-Transformers | ~300MB | ~90MB |
| ChromaDB | ~50MB | ~10MB |
| Porcupine | ~10MB | ~2MB |
| **Total** | **~500MB** | **~150MB** |

## Troubleshooting

### No Microphone Found
- Check microphone permissions
- Verify microphone is not muted
- Try specifying device index in audio_input.py

### Wake Word Not Detected
- Reduce sensitivity in config.yaml
- Speak clearly and closer to the microphone
- Check background noise levels

### No Reports Found
- Verify reports.json format is valid
- Ensure reports have unique IDs
- Check data/reports.json path in config

### Browser Not Opening
- Check URL format (must start with http:// or https://)
- Verify default browser is set
- Try running with sudo on Linux

## Adding New Reports

1. Edit `data/reports.json`
2. Add a new entry:
   ```json
   {
     "id": "unique_report_id",
     "name": "Report Display Name",
     "url": "https://...",
     "description": "Optional description"
   }
   ```
3. Restart the application

## Development

### Running Tests
```bash
pytest tests/
```

### Code Style
```bash
flake8 src/
black src/
```

## License

MIT License

## Acknowledgments

- [Vosk](https://alphacephei.com/vosk/) - Offline speech recognition
- [Picovoice Porcupine](https://github.com/Picovoice/porcupine) - Wake word detection
- [Sentence-Transformers](https://www.sbert.net/) - Text embeddings
- [ChromaDB](https://www.trychroma.com/) - Vector database
