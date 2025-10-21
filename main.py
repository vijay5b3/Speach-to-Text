import sounddevice as sd
import numpy as np
import warnings
import re
# suppress the specific deprecation warning from ctranslate2/pkg_resources
warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API",
    category=UserWarning,
    module="ctranslate2",
)

from faster_whisper import WhisperModel
import queue
import os
import threading
import itertools

MODEL_SIZE = "small"    # Options: "tiny", "small", "medium", "large-v2"
DEVICE = "cpu"         # Use "cuda" if you have a supported GPU
COMPUTE_TYPE = "int8"  # Use "float16" for GPU

# Quick model for low-latency partial transcripts
QUICK_MODEL_SIZE = "tiny"

# If True, print quick low-latency partials. These can be noisy for long recordings.
SHOW_QUICK = False

SAMPLE_RATE = 16000    # Whisper expects 16000 Hz audio
CHANNELS = 1           # Default: mono audio. Will be adjusted to the device if needed.
BLOCK_SECONDS = 8      # Transcribe every N seconds (increase to reduce fragmentation)

model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
try:
    quick_model = WhisperModel(QUICK_MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
except Exception:
    quick_model = None
audio_queue = queue.Queue()
processing_queue = queue.Queue(maxsize=40)  # audio blocks waiting for transcription
quick_processing_queue = queue.Queue(maxsize=6)  # small, fast queue for instant partials

def audio_callback(indata, frames, time, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())

# Geminai usage removed — print transcription directly for lower latency and reliability.


def _resample_to_target(signal: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Naive resampling using linear interpolation.

    signal: 1-D numpy float array
    Returns float32 array at target_sr.
    """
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


def main():
    print("Detecting audio devices...")

    # List devices and try to auto-detect a Windows WASAPI loopback (system audio) device.
    devices = sd.query_devices()
    loopback_output_device = None  # an output device we can use with WASAPI loopback
    normal_input_device = None     # e.g. "Stereo Mix" which is an input device
    wasapi_available = False

    try:
        hostapis = sd.query_hostapis()
        wasapi_index = next((i for i, h in enumerate(hostapis) if 'wasapi' in h['name'].lower()), None)
        wasapi_available = wasapi_index is not None
    except Exception:
        hostapis = []
        wasapi_index = None
        wasapi_available = False

    for idx, dev in enumerate(devices):
        name = dev['name'].lower()
        # Prefer a true output device that advertises "loopback" in its name
        if 'loopback' in name and dev.get('max_output_channels', 0) > 0:
            loopback_output_device = idx
            break
        # Fallback: some systems expose "Stereo Mix" or "What U Hear" as an input device
        if ('stereo mix' in name or 'what u hear' in name) and dev.get('max_input_channels', 0) > 0:
            normal_input_device = idx

    # Choose device: prefer detected loopback, else fall back to default input device
    stream_device = None
    extra_settings = None
    stream_channels = CHANNELS

    try:
        hostapis = sd.query_hostapis()
        wasapi_available = any('wasapi' in h['name'].lower() for h in hostapis)
    except Exception:
        wasapi_available = False

    # If we found an output device that supports loopback and WASAPI is available,
    # open the stream as an input but referencing the output device index with loopback enabled.
    if loopback_output_device is not None and wasapi_available:
        print(f"Found WASAPI loopback-capable output device: index={loopback_output_device} -> {devices[loopback_output_device]['name']}")
        # When using WASAPI loopback True, we must pass the OUTPUT device index to InputStream.
        stream_device = loopback_output_device
        try:
            extra_settings = sd.WasapiSettings(loopback=True)
        except Exception:
            extra_settings = None
        # For loopback we read from the device's output channels, so use max_output_channels
        stream_channels = min(max(1, devices[loopback_output_device].get('max_output_channels', 1)), 2)
    elif normal_input_device is not None:
        print(f"Found input device (e.g. Stereo Mix): index={normal_input_device} -> {devices[normal_input_device]['name']}")
        stream_device = normal_input_device
        stream_channels = min(max(1, devices[stream_device].get('max_input_channels', 1)), 2)
    else:
        default_input = sd.default.device[0] if isinstance(sd.default.device, tuple) else sd.default.device
        if default_input is None:
            # fallback: pick first device with input channels
            for idx, dev in enumerate(devices):
                if dev['max_input_channels'] > 0:
                    default_input = idx
                    break
        print(f"Using default input device: index={default_input} -> {devices[default_input]['name']}")
        stream_device = default_input
        stream_channels = min(max(1, devices[stream_device]['max_input_channels']), 2)

    # Use the device's default samplerate for opening the stream to avoid PortAudio errors.
    device_samplerate = int(devices[stream_device].get('default_samplerate', SAMPLE_RATE))
    print(f"Opening stream (device_samplerate={device_samplerate}, target_samplerate={SAMPLE_RATE}, channels={stream_channels})...\n")

    audio_buffer = np.empty((0, stream_channels), dtype="float32")

    # Background transcription worker
    stop_event = threading.Event()
    # Structures for delayed quick printing
    delayed_quick = {}
    delayed_lock = threading.Lock()
    quick_id_counter = itertools.count()
    recent_final_text = ""
    recent_quick_text = ""

    def quick_transcription_worker():
        """Low-latency worker: takes short audio arrays and produces quick, lower-quality text."""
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
                    if not txt or txt == "." or len(txt) < 2:
                        continue
                    # skip quick scheduling if it duplicates recent final or recent quick
                    with delayed_lock:
                        if recent_final_text and txt in recent_final_text:
                            continue
                        if recent_quick_text and txt == recent_quick_text:
                            continue
                        if not SHOW_QUICK:
                            # don't schedule any quick prints when disabled
                            recent_quick_text = txt
                            continue
                        qid = next(quick_id_counter)
                        def do_print(t=txt, qid=qid):
                            # before printing, check if a final has already covered this text
                            with delayed_lock:
                                if recent_final_text and t in recent_final_text:
                                    return
                                # print and record as recent_quick
                                print(f"[quick] {t}")
                                nonlocal recent_quick_text
                                recent_quick_text = t
                                # remove self from delayed_quick if present
                                delayed_quick.pop(qid, None)
                        timer = threading.Timer(0.8, do_print)
                        delayed_quick[qid] = (timer, txt)
                        timer.start()
            except Exception:
                pass
            finally:
                quick_processing_queue.task_done()

    quick_worker = threading.Thread(target=quick_transcription_worker, daemon=True)
    quick_worker.start()

    def transcription_worker():
        """Worker thread: takes resampled numpy float32 audio arrays from processing_queue and transcribes them."""
        while not stop_event.is_set():
            try:
                item = processing_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            audio_block = item
            try:
                # Do the expensive transcription in background
                segments, info = model.transcribe(audio_block, language="en")
                # Combine segments into a single cleaned transcript for this block
                parts = []
                for segment in segments:
                    if not segment or not getattr(segment, 'text', None):
                        continue
                    t = (segment.text or "").strip()
                    if not t or t == "." or len(t) < 3:
                        continue
                    parts.append(t)
                if not parts:
                    continue
                joined = " ".join(parts)
                # basic cleaning: remove bracketed tokens like [quick] or [laughter], repeated dots, and extra spaces
                def clean_text(s: str) -> str:
                    s = re.sub(r"\[[^\]]+\]", "", s)  # remove [tokens]
                    s = re.sub(r"\s+", " ", s)  # collapse whitespace
                    s = re.sub(r"\.{2,}", ".", s)  # collapse multiple dots
                    s = s.strip()
                    # capitalize first letter
                    if s:
                        s = s[0].upper() + s[1:]
                    return s

                final_text = clean_text(joined)
                if not final_text:
                    continue
                # Cancel any scheduled quick prints that match or are substrings of this final text
                with delayed_lock:
                    to_cancel = [k for k, (_, v) in delayed_quick.items() if v == final_text or v in final_text or final_text in v]
                    for k in to_cancel:
                        timer, _ = delayed_quick.pop(k, (None, None))
                        if timer:
                            timer.cancel()
                    # record recent final so future quicks that are substrings are skipped
                    recent_final_text = final_text
                # Print final transcription
                print(final_text)
            except Exception as e:
                print(f"Transcription worker error: {e}")
            finally:
                processing_queue.task_done()

    worker = threading.Thread(target=transcription_worker, daemon=True)
    worker.start()

    # Try to open an InputStream with several fallbacks to avoid PortAudio 'Invalid device' errors
    def try_open_stream(device, samplerate, channels, extra):
        try:
            return sd.InputStream(device=device, samplerate=samplerate, channels=channels, dtype="float32", callback=audio_callback, extra_settings=extra)
        except Exception as e:
            print(f"Failed to open stream device={device} sr={samplerate} ch={channels} extra={bool(extra)} -> {e}")
            return None

    stream = None
    # Candidate devices to try: selected device, default input, and None (system default)
    default_input = sd.default.device[0] if isinstance(sd.default.device, tuple) else sd.default.device
    device_candidates = []
    if stream_device is not None:
        device_candidates.append(stream_device)
    if normal_input_device is not None and normal_input_device not in device_candidates:
        device_candidates.append(normal_input_device)
    if default_input is not None and default_input not in device_candidates:
        device_candidates.append(default_input)
    device_candidates.append(None)

    # Try combinations: candidate device, samplerate (device_samplerate or SAMPLE_RATE), channels (stream_channels, 1)
    for dev in device_candidates:
        for sr in (device_samplerate, SAMPLE_RATE):
            for ch in (stream_channels, 1):
                stream = try_open_stream(dev, int(sr), int(ch), extra_settings)
                if stream is not None:
                    print(f"Opened stream on device={dev} sr={sr} ch={ch}")
                    break
            if stream is not None:
                break
        if stream is not None:
            break

    if stream is None:
        raise RuntimeError("Unable to open an audio input stream with any tested device/settings")

    try:
        with stream:
            while True:
                # Collect audio chunks at the device samplerate until we have enough for BLOCK_SECONDS
                while audio_buffer.shape[0] < device_samplerate * BLOCK_SECONDS:
                    chunk = audio_queue.get()
                    # chunk shape: (frames, channels) or (frames,) for mono
                    if chunk.ndim == 1:
                        chunk = chunk.reshape(-1, stream_channels)
                    audio_buffer = np.concatenate([audio_buffer, chunk])

                # Take exactly BLOCK_SECONDS of audio at device_samplerate
                frames_needed = int(device_samplerate * BLOCK_SECONDS)
                audio_block = audio_buffer[:frames_needed]
                audio_buffer = audio_buffer[frames_needed:]

                # If stereo (2 channels), convert to mono by averaging channels
                if audio_block.ndim == 2 and audio_block.shape[1] > 1:
                    mono_device = audio_block.mean(axis=1)
                else:
                    mono_device = np.squeeze(audio_block)

                # Resample from device samplerate to model SAMPLE_RATE (16000)
                if device_samplerate != SAMPLE_RATE:
                    audio_data = _resample_to_target(mono_device, device_samplerate, SAMPLE_RATE)
                else:
                    audio_data = mono_device.astype("float32")

                # Submit to background worker; block briefly to give worker a chance to catch up
                try:
                    processing_queue.put(audio_data, timeout=0.5)
                except queue.Full:
                    # Worker is still too slow — skip this block (silent to avoid clutter)
                    pass
                # Also submit a smaller slice for the quick worker if available
                try:
                    if quick_model is not None:
                        # submit a short half-second slice if available
                        short_len = int(SAMPLE_RATE * 0.5)
                        short_slice = audio_data[:short_len] if audio_data.shape[0] >= short_len else audio_data
                        quick_processing_queue.put_nowait(short_slice)
                except queue.Full:
                    pass
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        # signal worker to stop and wait for it
        stop_event.set()
        try:
            processing_queue.put_nowait(None)
        except Exception:
            pass
        try:
            quick_processing_queue.put_nowait(None)
        except Exception:
            pass
        worker.join(timeout=2)
        try:
            quick_worker.join(timeout=1)
        except Exception:
            pass

if __name__ == "__main__":
    main()

