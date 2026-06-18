from voice_input import record_audio
from voice_input import transcribe_audio

record_audio()

text = transcribe_audio()

print(text)