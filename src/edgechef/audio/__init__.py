"""text-to-speech integration."""

from edgechef.audio.audio_player import AudioPlayer
from edgechef.audio.tts import BaseTTS, EspeakTTS, NullTTS, PiperTTS, create_tts

__all__ = ["AudioPlayer", "BaseTTS", "EspeakTTS", "NullTTS", "PiperTTS", "create_tts"]
