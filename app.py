from flask import Flask, render_template, jsonify
from flask_socketio import SocketIO, emit
import sounddevice as sd
import numpy as np
import warnings
import re
import threading
import queue
import itertools

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API",
    category=UserWarning,
    module="ctranslate2",
)

from faster_whisper import WhisperModel

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Configuration
MODEL_SIZE = "small"   # Using small model for better sentence recognition
DEVICE = "cpu"
COMPUTE_TYPE = "int8"
QUICK_MODEL_SIZE = "tiny"
SHOW_QUICK = False     # Disabled quick transcriptions to avoid fragments
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SECONDS = 5      # Increased to 5 seconds to capture complete sentences

# Global variables
model = None
quick_model = None
audio_queue = queue.Queue()
processing_queue = queue.Queue(maxsize=60)  # Increased from 40 to 60
quick_processing_queue = queue.Queue(maxsize=10)  # Increased from 6 to 10
stop_event = threading.Event()
stream = None
transcription_buffer = []

def initialize_models():
    global model, quick_model
    print("Loading models...")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    try:
        quick_model = WhisperModel(QUICK_MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    except Exception:
        quick_model = None
    print("Models loaded successfully!")

def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())

def _resample_to_target(signal: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return signal.astype("float32")
    if signal.size == 0:
        return signal.astype("float32")
    orig_len = signal.shape[0]
    target_len = int(round(orig_len * (target_sr / float(orig_sr))))
    if target_len < 1:
        return np.zeros((0,), dtype="float32")
    old_indices = np.linspace(0, orig_len - 1, num=orig_len)
    new_indices = np.linspace(0, orig_len - 1, num=target_len)
    resampled = np.interp(new_indices, old_indices, signal).astype("float32")
    return resampled

def clean_text(s: str) -> str:
    s = re.sub(r"\[[^\]]+\]", "", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\.{2,}", ".", s)
    s = s.strip()
    if s:
        s = s[0].upper() + s[1:]
    return s

def quick_transcription_worker():
    delayed_quick = {}
    delayed_lock = threading.Lock()
    quick_id_counter = itertools.count()
    recent_final_text = ""
    recent_quick_text = ""
    
    if quick_model is None:
        return
    
    while not stop_event.is_set():
        try:
            item = quick_processing_queue.get(timeout=0.2)
        except queue.Empty:
            continue
        if item is None:
            break
        try:
            segments, _ = quick_model.transcribe(item, language="en")
            for seg in segments:
                txt = (seg.text or "").strip()
                if not txt or txt == ".":  # Removed length check to show shorter phrases
                    continue
                
                with delayed_lock:
                    if recent_final_text and txt in recent_final_text:
                        continue
                    if recent_quick_text and txt == recent_quick_text:
                        continue
                    
                    # Emit quick transcription to UI
                    if SHOW_QUICK:
                        print(f"[quick] {txt}")
                        try:
                            socketio.emit('quick_transcription', {'text': txt})
                            print(f"  -> Emitted to UI: quick_transcription")
                        except Exception as e:
                            print(f"  -> Error emitting quick: {e}")
                    
                    recent_quick_text = txt
        except Exception as e:
            print(f"Quick transcription error: {e}")
        finally:
            quick_processing_queue.task_done()

def transcription_worker():
    recent_final_text = ""
    
    while not stop_event.is_set():
        try:
            item = processing_queue.get(timeout=0.5)
        except queue.Empty:
            continue
        if item is None:
            break
        
        audio_block = item
        try:
            segments, info = model.transcribe(audio_block, language="en")
            parts = []
            for segment in segments:
                if not segment or not getattr(segment, 'text', None):
                    continue
                t = (segment.text or "").strip()
                if not t or t == ".":
                    continue
                parts.append(t)
            
            if not parts:
                continue
            
            joined = " ".join(parts)
            final_text = clean_text(joined)
            
            # Skip if text is too short (less than 5 words) - avoid incomplete phrases
            if not final_text or len(final_text.split()) < 5:
                continue
            
            # Emit final transcription to UI
            print(f"[final] {final_text}")
            try:
                socketio.emit('final_transcription', {'text': final_text})
                print(f"  -> Emitted to UI: final_transcription")
            except Exception as e:
                print(f"  -> Error emitting final: {e}")
            
            # Add to buffer
            transcription_buffer.append(final_text)
            if len(transcription_buffer) > 100:
                transcription_buffer.pop(0)
            
            recent_final_text = final_text
            
        except Exception as e:
            print(f"Transcription worker error: {e}")
        finally:
            processing_queue.task_done()

def start_audio_stream():
    global stream
    
    print("Detecting audio devices...")
    devices = sd.query_devices()
    loopback_output_device = None
    normal_input_device = None
    wasapi_available = False

    try:
        hostapis = sd.query_hostapis()
        wasapi_available = any('wasapi' in h['name'].lower() for h in hostapis)
    except Exception:
        wasapi_available = False

    for idx, dev in enumerate(devices):
        name = dev['name'].lower()
        if 'loopback' in name and dev.get('max_output_channels', 0) > 0:
            loopback_output_device = idx
            break
        if ('stereo mix' in name or 'what u hear' in name) and dev.get('max_input_channels', 0) > 0:
            normal_input_device = idx

    stream_device = None
    extra_settings = None
    stream_channels = CHANNELS

    if loopback_output_device is not None and wasapi_available:
        print(f"Using WASAPI loopback device: {devices[loopback_output_device]['name']}")
        stream_device = loopback_output_device
        try:
            extra_settings = sd.WasapiSettings(loopback=True)
        except Exception:
            extra_settings = None
        stream_channels = min(max(1, devices[loopback_output_device].get('max_output_channels', 1)), 2)
    elif normal_input_device is not None:
        print(f"Using input device: {devices[normal_input_device]['name']}")
        stream_device = normal_input_device
        stream_channels = min(max(1, devices[stream_device].get('max_input_channels', 1)), 2)
    else:
        default_input = sd.default.device[0] if isinstance(sd.default.device, tuple) else sd.default.device
        print(f"Using default input device: {devices[default_input]['name']}")
        stream_device = default_input
        stream_channels = min(max(1, devices[stream_device]['max_input_channels']), 2)

    device_samplerate = int(devices[stream_device].get('default_samplerate', SAMPLE_RATE))
    
    # Try to open stream
    for sr in (device_samplerate, SAMPLE_RATE):
        for ch in (stream_channels, 1):
            try:
                stream = sd.InputStream(
                    device=stream_device,
                    samplerate=int(sr),
                    channels=int(ch),
                    dtype="float32",
                    callback=audio_callback,
                    extra_settings=extra_settings
                )
                print(f"Stream opened: device={stream_device}, sr={sr}, channels={ch}")
                return stream, device_samplerate, stream_channels
            except Exception as e:
                print(f"Failed to open stream: {e}")
                continue
    
    raise RuntimeError("Unable to open audio stream")

def audio_processing_loop(device_samplerate, stream_channels):
    audio_buffer = np.empty((0, stream_channels), dtype="float32")
    
    while not stop_event.is_set():
        try:
            while audio_buffer.shape[0] < device_samplerate * BLOCK_SECONDS:
                try:
                    chunk = audio_queue.get(timeout=0.5)
                except queue.Empty:
                    if stop_event.is_set():
                        return
                    continue
                
                if chunk.ndim == 1:
                    chunk = chunk.reshape(-1, stream_channels)
                audio_buffer = np.concatenate([audio_buffer, chunk])

            frames_needed = int(device_samplerate * BLOCK_SECONDS)
            audio_block = audio_buffer[:frames_needed]
            audio_buffer = audio_buffer[frames_needed:]

            if audio_block.ndim == 2 and audio_block.shape[1] > 1:
                mono_device = audio_block.mean(axis=1)
            else:
                mono_device = np.squeeze(audio_block)

            if device_samplerate != SAMPLE_RATE:
                audio_data = _resample_to_target(mono_device, device_samplerate, SAMPLE_RATE)
            else:
                audio_data = mono_device.astype("float32")

            # Check for silence - skip if audio is too quiet
            audio_rms = np.sqrt(np.mean(audio_data**2))
            if audio_rms < 0.01:  # Silence threshold
                continue

            try:
                processing_queue.put(audio_data, timeout=0.5)
            except queue.Full:
                pass

            try:
                if quick_model is not None:
                    short_len = int(SAMPLE_RATE * 1.0)  # Reduced to 1 second for faster quick transcriptions
                    short_slice = audio_data[:short_len] if audio_data.shape[0] >= short_len else audio_data
                    quick_processing_queue.put_nowait(short_slice)
            except queue.Full:
                pass
                
        except Exception as e:
            print(f"Audio processing error: {e}")
            if stop_event.is_set():
                break

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/transcriptions')
def get_transcriptions():
    return jsonify({'transcriptions': transcription_buffer})

@socketio.on('connect')
def handle_connect():
    print('Client connected')
    emit('connection_response', {'data': 'Connected to transcription server'})

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')

@socketio.on('start_transcription')
def handle_start():
    global stream, stop_event
    
    try:
        if stream is None:
            stop_event.clear()
            
            # Start workers
            quick_worker = threading.Thread(target=quick_transcription_worker, daemon=True)
            quick_worker.start()
            
            worker = threading.Thread(target=transcription_worker, daemon=True)
            worker.start()
            
            # Start audio stream
            stream, device_samplerate, stream_channels = start_audio_stream()
            stream.start()
            
            # Start audio processing in separate thread
            audio_thread = threading.Thread(
                target=audio_processing_loop,
                args=(device_samplerate, stream_channels),
                daemon=True
            )
            audio_thread.start()
            
            emit('status', {'message': 'Transcription started'})
            print("Transcription started")
        else:
            emit('status', {'message': 'Transcription already running'})
    except Exception as e:
        emit('error', {'message': str(e)})
        print(f"Error starting transcription: {e}")

@socketio.on('stop_transcription')
def handle_stop():
    global stream, stop_event
    
    try:
        if stream is not None:
            stop_event.set()
            stream.stop()
            stream.close()
            stream = None
            
            # Clear queues
            while not audio_queue.empty():
                try:
                    audio_queue.get_nowait()
                except:
                    break
            
            emit('status', {'message': 'Transcription stopped'})
            print("Transcription stopped")
        else:
            emit('status', {'message': 'Transcription not running'})
    except Exception as e:
        emit('error', {'message': str(e)})
        print(f"Error stopping transcription: {e}")

if __name__ == '__main__':
    initialize_models()
    socketio.run(app, debug=True, host='127.0.0.1', port=5000, allow_unsafe_werkzeug=True)
