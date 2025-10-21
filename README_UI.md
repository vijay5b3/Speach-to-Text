# Real-Time Speech-to-Text Web UI

## 🎉 New Web Interface!

This project now includes a beautiful web-based UI to view real-time transcriptions in your browser!

## Features

✨ **Real-time Display** - See transcriptions appear instantly in your browser
🎨 **Beautiful Design** - Modern, gradient UI with smooth animations
⚡ **Quick Transcriptions** - View low-latency partial transcripts (yellow boxes)
✅ **Final Transcriptions** - See high-quality final transcripts (blue boxes)
📊 **Word Counter** - Track total words transcribed
🎛️ **Easy Controls** - Start, Stop, and Clear buttons
🔄 **Auto-scroll** - Automatically scrolls to show latest transcriptions

## How to Run

### Option 1: Web UI (Recommended)

1. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Flask app**:
   ```bash
   python app.py
   ```

3. **Open your browser** and go to:
   ```
   http://127.0.0.1:5000
   ```

4. **Click "Start Transcription"** and play any audio on your computer!

### Option 2: Command Line (Original)

Run the original terminal-based version:
```bash
python main.py
```

## UI Features Explained

### 🟨 Quick Transcriptions (Yellow)
- Fast, low-latency partial transcripts
- May contain some noise or inaccuracies
- Appears within ~1 second

### 🟦 Final Transcriptions (Blue)
- High-quality, accurate transcripts
- Appears every 8 seconds
- Uses the main Whisper model

### Controls
- **▶️ Start** - Begin capturing and transcribing audio
- **⏹️ Stop** - Pause transcription
- **🗑️ Clear** - Remove all transcriptions from view

## Configuration

You can modify settings in `app.py`:

```python
MODEL_SIZE = "small"      # Options: "tiny", "small", "medium", "large-v2"
DEVICE = "cpu"           # Use "cuda" for GPU acceleration
SHOW_QUICK = True        # Show quick transcriptions (yellow boxes)
BLOCK_SECONDS = 8        # Seconds between final transcriptions
```

## Troubleshooting

### No audio is being captured:
1. Make sure "Stereo Mix" is enabled (Windows)
2. Or install VB-Audio Cable for system audio capture
3. Check that audio is playing on your computer

### Models take too long to load:
- Use a smaller model: Change `MODEL_SIZE = "tiny"`
- The first time you run it, models need to be downloaded

### Port 5000 already in use:
Change the port in `app.py`:
```python
socketio.run(app, host='127.0.0.1', port=5001)
```

## System Requirements

- Python 3.8+
- 4GB+ RAM recommended
- Internet connection (first run to download models)
- Windows: Enable "Stereo Mix" or install VB-Audio Cable
- Mac: Install BlackHole
- Linux: Use PulseAudio monitor

## Notes

- The UI uses WebSockets for real-time communication
- Transcriptions are stored in memory (cleared on server restart)
- Maximum 100 transcriptions stored in buffer
- Works best with clear speech and minimal background noise

Enjoy your real-time transcription experience! 🎤✨
