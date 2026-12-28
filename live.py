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

mic = audio.open(
    format=pyaudio.paInt16,
    channels=CHANNELS,
    rate=RATE,
    input=True,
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

def catch(stream, bucket):
    while True:
        bucket.put(stream.read(CHUNK))

def listen(name, bucket):
    half_second = int(RATE / CHUNK / 2)
    full = int(RATE / CHUNK * SECONDS)
    while True:
        recording = []
        while True:
            for i in range(half_second):
                recording.append(bucket.get())
            if paused(recording) or len(recording) >= full:
                break
        orders.put((name, recording))      

def write():
    while True:
        name, recording = orders.get()
        segments, info = model.transcribe(to_wav(recording),temperature=0)
        for i in segments:
            if i.no_speech_prob < 0.3:
                print(name + ":", i.text)            

def add_source(name, stream):
    bucket = queue.Queue()
    threading.Thread(target=catch, args=(stream, bucket), daemon=True).start()
    threading.Thread(target=listen, args=(name, bucket), daemon=True).start()

add_source("Them", stream)
add_source("Me", mic)
threading.Thread(target=write, daemon=True).start()
input("Listening. Press Enter to stop.\n")