"""
Speech-to-text test (no bot, no API key needed).

Run the script, press Enter to start listening, then speak and pause to stop.
    pip install faster-whisper sounddevice
    python listen_test.py
"""
import numpy as np
import sounddevice as sd
import time
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000   # Whisper expects 16 kHz audio
MODEL_SIZE = "base"   # "tiny" is faster, "small" is more accurate (bigger download)
LANGUAGE = "en"       # "ar" for Arabic, or None to let Whisper detect the language

model = None


def record():
    """Record speech automatically, stopping after a pause."""
    frames = []
    threshold = 0.01
    silence_limit = int(SAMPLE_RATE * 1.2)
    silence_frames = 0
    started = False
    start_deadline = time.monotonic() + 30
    recording_deadline = None

    print("  Listening... speak a phrase, then pause. ")
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        while time.monotonic() < (recording_deadline or start_deadline):
            audio, _overflowed = stream.read(1024)
            volume = float(np.sqrt(np.mean(audio ** 2)))
            if not started:
                if volume < threshold:
                    continue
                started = True
                recording_deadline = time.monotonic() + 15
                print("  Recording...")

            frames.append(audio.copy())
            if volume < threshold:
                silence_frames += len(audio)
                if silence_frames >= silence_limit:
                    break
            else:
                silence_frames = 0
    if not frames:
        return None
    return np.concatenate(frames, axis=0).flatten()


def transcribe(audio):
    """Turn recorded audio into text."""
    global model
    if model is None:
        print(f"Loading cached speech model '{MODEL_SIZE}'...")
        model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8", local_files_only=True)
    segments, _info = model.transcribe(audio, language=LANGUAGE, beam_size=1)
    return " ".join(segment.text.strip() for segment in segments).strip()


def listen_once():
    """Record one utterance, transcribe it, and return the recognized text."""
    audio = record()
    if audio is None or len(audio) < SAMPLE_RATE // 2:
        print("  That was too short. Try again.\n")
        return None
    if float(np.max(np.abs(audio))) < 0.01:
        print("  The recording is almost silent. Check microphone permission and input volume.\n")
        return None

    text = transcribe(audio)
    if text:
        print(f"  Heard: {text}\n")
        return text
    print("  I didn't catch any words. Try again.\n")
    return None


def main():
    """Run the standalone speech-to-text test until the user quits."""
    while True:
        command = input("Press Enter to listen (or type 'quit'): ").strip().lower()
        if command in {"quit", "exit"}:
            break
        listen_once()


if __name__ == "__main__":
    main()
