"""
Speech-to-text test (no bot, no API key needed).

Press Enter, speak, press Enter again. The script prints what it heard.
    pip install faster-whisper sounddevice
    python listen_test.py
"""
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000   # Whisper expects 16 kHz audio
MODEL_SIZE = "base"   # "tiny" is faster, "small" is more accurate (bigger download)
LANGUAGE = "en"       # "ar" for Arabic, or None to let Whisper detect the language

model = None


def record():
    """Record from the default microphone until the user presses Enter."""
    frames = []

    def callback(indata, frame_count, time_info, status):
        frames.append(indata.copy())   # called by the audio system with each small chunk

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback):
        input("  Recording... speak now, then press Enter to stop. ")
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
        command = input("Press Enter to start recording (or type 'quit'): ").strip().lower()
        if command in {"quit", "exit"}:
            break
        listen_once()


if __name__ == "__main__":
    main()
