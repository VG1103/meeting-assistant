import io
import queue
import threading
import wave

import pyaudiowpatch as pyaudio
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.vad import get_speech_timestamps, VadOptions

model = WhisperModel("base.en", device="cpu", compute_type="int8")

CHUNK = 1024
SECONDS = 10

audio = pyaudio.PyAudio()
speaker = audio.get_default_wasapi_loopback()
CHANNELS = speaker["maxInputChannels"]
RATE = int(speaker["defaultSampleRate"])

stream = audio.open(
    format=pyaudio.paInt16,
    channels=CHANNELS,
    rate=RATE,
    input=True,
    input_device_index=speaker["index"],
    frames_per_buffer=CHUNK,
)
orders = queue.Queue()

def to_wav(recording):
    box = io.BytesIO()
    file = wave.open(box, "wb")
    file.setnchannels(CHANNELS)
    file.setsampwidth(2)
    file.setframerate(RATE)
    file.writeframes(b"".join(recording))
    file.close()
    box.seek(0)
    return box

rules = VadOptions(min_silence_duration_ms=500, speech_pad_ms=0)

def paused(recording):
    sound = decode_audio(to_wav(recording))
    parts = get_speech_timestamps(sound, rules)
    if len(parts) == 0:
        return False
    return parts[-1]["end"] < len(sound)

def listen():
    half_second = int(RATE / CHUNK / 2)
    full = int(RATE / CHUNK * SECONDS)
    for number in range(6):
        recording = []
        while True:
            for i in range(half_second):
                recording.append(stream.read(CHUNK))
            if paused(recording) or len(recording) >= full:
                break
        orders.put(recording)
    orders.put(None)

def write():
    while True:
        recording = orders.get()
        if recording is None:
            break
        segments, info = model.transcribe(to_wav(recording))
        for i in segments:
            print(i.text)
threading.Thread(target=listen).start()
write()
stream.close()
audio.terminate()