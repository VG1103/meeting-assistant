import pyaudiowpatch as pyaudio
import wave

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

pieces = int(RATE / CHUNK * SECONDS)
recording = []

print("Recording...")
for i in range(pieces):
    record = stream.read(CHUNK)
    recording.append(record)
print("Done")
print(len(recording))
stream.close()

audio.terminate()

file = wave.open("system.wav", "wb")
file.setnchannels(2)
file.setsampwidth(2)
file.setframerate(RATE)
file.writeframes(b"".join(recording))
file.close()
print("Saved")