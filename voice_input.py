import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel

# Load Whisper model
model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

def record_audio(
    filename="input.wav",
    duration=5,
    sample_rate=16000
):

    print("🎤 Recording...")

    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="int16"
    )

    sd.wait()

    write(filename, sample_rate, audio)

    print("✅ Recording complete")

def transcribe_audio(
    filename="input.wav"
):

    segments, _ = model.transcribe(filename)

    text = ""

    for segment in segments:
        text += segment.text

    return text