"""Service boundaries and validation for the AI Voice Assistant."""
from __future__ import annotations

from collections import deque
from io import BytesIO
import re
from pathlib import PurePath
from threading import Lock
from time import monotonic
import wave

TRANSCRIPTION_MODEL = "whisper-large-v3-turbo"
DEFAULT_CHAT_MODEL = "openai/gpt-oss-20b"
MAX_AUDIO_BYTES = 6 * 1024 * 1024
MAX_WAV_SECONDS = 120
MAX_QUESTION_CHARS = 2000
LANGUAGES = {"English": "en", "Tamil": "ta", "Hindi": "hi"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".mp4", ".mpeg", ".mpga"}


class UserFacingError(Exception):
    """An error safe to display without leaking credentials or provider internals."""


def validate_question(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise UserFacingError("Please enter or record a clear question.")
    if len(text) > MAX_QUESTION_CHARS:
        raise UserFacingError(f"Please keep the question under {MAX_QUESTION_CHARS:,} characters.")
    return text


def validate_audio(filename: str, data: bytes, *, shared: bool = False) -> tuple[str, bytes]:
    name = PurePath(filename or "recording.wav").name
    extension = PurePath(name).suffix.lower()
    if extension not in AUDIO_EXTENSIONS:
        raise UserFacingError("Please use a supported audio file such as WAV, MP3 or M4A.")
    if not data:
        raise UserFacingError("No recording was received. Record again or upload an audio file.")
    if len(data) > MAX_AUDIO_BYTES:
        raise UserFacingError("Audio must be 6 MB or less.")
    if shared and extension != ".wav":
        raise UserFacingError("For the shared demo, use the microphone or a WAV file up to 2 minutes. Other formats are available with your own API key.")
    if extension == ".wav":
        try:
            with wave.open(BytesIO(data), "rb") as source:
                rate, frames = source.getframerate(), source.getnframes()
                if not rate or not frames:
                    raise UserFacingError("The audio recording is empty.")
                if frames / rate > MAX_WAV_SECONDS:
                    raise UserFacingError("Please record a question no longer than 2 minutes.")
        except (wave.Error, EOFError) as exc:
            raise UserFacingError("This WAV recording could not be read. Please record again.") from exc
    return name, data


def provider_error(exc: Exception, step: str) -> UserFacingError:
    status = getattr(exc, "status_code", None)
    if status in (401, 403):
        return UserFacingError("Groq rejected this API key or does not allow this model. Check the key and project permissions.")
    if status == 429:
        return UserFacingError("Groq's request or usage limit was reached. Wait a moment or check your account limits.")
    if status == 404:
        return UserFacingError("The configured Groq model is unavailable for this account. Check the model settings.")
    if status in (400, 413, 422):
        return UserFacingError(f"{step} could not process this input. Try a shorter question or a clearer recording.")
    if status and status >= 500:
        return UserFacingError("Groq is temporarily unavailable. Please try again later.")
    return UserFacingError(f"{step} could not connect to Groq. Check the connection and try again.")


def transcribe(client, filename: str, data: bytes, *, shared: bool = False) -> str:
    name, validated = validate_audio(filename, data, shared=shared)
    try:
        result = client.audio.transcriptions.create(
            file=(name, validated),
            model=TRANSCRIPTION_MODEL,
            response_format="json",
            temperature=0.0,
        )
    except Exception as exc:
        raise provider_error(exc, "Speech recognition") from exc
    question = (getattr(result, "text", "") or "").strip()
    if not question:
        raise UserFacingError("No speech was detected. Try speaking clearly and recording again.")
    return validate_question(question)


def generate_answer(client, question: str, history: list[dict], language: str, model: str) -> str:
    question = validate_question(question)
    messages = [{"role": "system", "content": (
        f"You are a helpful voice assistant. Respond in {language} using clear, natural spoken language. "
        "Keep most replies under 150 words, avoid heavy Markdown, and be honest when you are unsure. "
        "Do not claim the ability to open websites, access live data, or perform actions unless provided."
    )}]
    for turn in history[-4:]:
        messages += [
            {"role": "user", "content": turn["question"][:MAX_QUESTION_CHARS]},
            {"role": "assistant", "content": turn["answer"][:2500]},
        ]
    messages.append({"role": "user", "content": question})
    params = {
        "model": model,
        "messages": messages,
        "temperature": 0.3,
        "max_completion_tokens": 1024,
    }
    if model.startswith("openai/gpt-oss-"):
        params["reasoning_effort"] = "low"
    try:
        result = client.chat.completions.create(**params)
        answer = (result.choices[0].message.content or "").strip()
    except Exception as exc:
        raise provider_error(exc, "AI response") from exc
    if not answer:
        raise UserFacingError("The AI returned an empty answer. Try asking again.")
    return answer


def generate_speech(answer: str, language: str, *, factory=None) -> bytes:
    if factory is None:
        from gtts import gTTS
        factory = gTTS
    text = re.sub(r"[*#_`]", "", answer).strip()
    if not text:
        raise UserFacingError("There is no response text to read aloud.")
    try:
        output = BytesIO()
        factory(text=text, lang=LANGUAGES[language], timeout=(5, 20)).write_to_fp(output)
        audio = output.getvalue()
        if not audio:
            raise RuntimeError("empty audio")
        return audio
    except Exception as exc:
        raise UserFacingError("Audio playback generation failed. Your text answer is available; you can retry the audio.") from exc


class SharedBudget:
    """Process-level limit for an explicitly configured public server key."""
    def __init__(self, hourly_limit: int = 20, window: int = 3600):
        self.limit = hourly_limit
        self.window = window
        self.events = deque()
        self.lock = Lock()

    def reserve(self) -> bool:
        with self.lock:
            now = monotonic()
            while self.events and self.events[0] <= now - self.window:
                self.events.popleft()
            if len(self.events) >= self.limit:
                return False
            self.events.append(now)
            return True
