from faster_whisper.audio import decode_audio
from faster_whisper.vad import get_speech_timestamps, VadOptions

sound = decode_audio("system.wav")

rules = VadOptions(
    min_silence_duration_ms=500,
    max_speech_duration_s=5,
)

for part in get_speech_timestamps(sound, rules):
    print(part["start"] / 16000, "to", part["end"] / 16000)