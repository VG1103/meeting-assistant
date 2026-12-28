import pyaudiowpatch as pyaudio
import wave

RATE = 16000
CHUNK = 1024
SECONDS = 10

audio = pyaudio.PyAudio()
mic = audio.get_default_input_device_info()
print(mic["name"])

stream = audio.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=RATE,
    input=True,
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

file = wave.open("test.wav", "wb")
file.setnchannels(1)
file.setsampwidth(2)
file.setframerate(RATE)
file.writeframes(b"".join(recording))
file.close()
print("Saved")