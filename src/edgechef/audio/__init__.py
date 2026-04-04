"""text-to-speech integration."""

from edgechef.audio.tts import BaseTTS, EspeakTTS, NullTTS, PiperTTS, create_tts

__all__ = ["BaseTTS", "EspeakTTS", "NullTTS", "PiperTTS", "create_tts"]
