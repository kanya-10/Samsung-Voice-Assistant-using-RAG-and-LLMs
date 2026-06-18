from gtts import gTTS
import pygame
import uuid

pygame.mixer.init()

def speak(text):

    filename = f"{uuid.uuid4()}.mp3"

    tts = gTTS(
        text=text,
        lang="en"
    )

    tts.save(filename)

    pygame.mixer.music.load(filename)

    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

    pygame.mixer.music.stop()
    pygame.mixer.music.unload()