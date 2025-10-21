# Real-Time System Audio Speech-to-Text using faster-whisper

## Features

- Captures system audio in real-time.
- Transcribes speech using SYSTRAN/faster-whisper.
- Prints results in the terminal.

## Requirements

- Python 3.8+
- `ffmpeg` (may be needed for system audio routing)
- pip packages:
  - faster-whisper
  - sounddevice
  - numpy

## Usage

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Set up your OS to allow capturing system audio:
   - **Windows:** Enable "Stereo Mix" or install VB-Audio Cable.
   - **Mac:** Use BlackHole or Loopback.
   - **Linux:** Use PulseAudio/ALSA monitor.
3. Run the script:
   ```
   python main.py
   ```
4. Play any audio on your computer (YouTube, Zoom, etc.).
5. Watch transcriptions appear in your terminal.

## Notes

- By default, the script captures from the default input device.
- To select a specific device, use `sd.query_devices()` and pass the `device` argument to `sd.InputStream`.
- For best results, set up a virtual audio device for system audio and select it as input.

## Troubleshooting

If you see only silence, set up a virtual audio device for system audio and select it as your input device. For help, see documentation for:
- [VB-Audio Cable (Windows)](https://vb-audio.com/Cable/)
- [BlackHole (Mac)](https://github.com/ExistentialAudio/BlackHole)
- [PulseAudio (Linux)](https://wiki.archlinux.org/title/PulseAudio)

## Customization

- Change `MODEL_SIZE` in `main.py` for speed/accuracy tradeoff.
- Use `"cuda"` for GPU acceleration.