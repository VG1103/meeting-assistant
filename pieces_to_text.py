from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from faster_whisper.vad import get_speech_timestamps, VadOptions

model = WhisperModel("base.en", device="cpu", compute_type="int8")
sound = decode_audio("system.wav")

rules = VadOptions(
    min_silence_duration_ms=500,
    max_speech_duration_s=5,
)
for part in get_speech_timestamps(sound, rules):
    piece = sound[part["start"]:part["end"]]
    segments, info = model.transcribe(piece)
    for i in segments:
        print(i.text)