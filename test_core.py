import unittest
from io import BytesIO
from types import SimpleNamespace
import wave

from assistant_core import (
    SharedBudget, UserFacingError, validate_question, validate_audio,
    transcribe, generate_answer, generate_speech,
)

def recording():
    output = BytesIO()
    with wave.open(output, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    return output.getvalue()

class Calls:
    def __init__(self):
        self.params = None
    def create(self, **kwargs):
        self.params = kwargs
        if "file" in kwargs:
            return SimpleNamespace(text="What is machine learning?")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Machine learning helps systems learn from data."))])

class FakeTTS:
    def __init__(self, text, lang, timeout):
        self.lang = lang
    def write_to_fp(self, fp):
        fp.write(b"fake-mp3-for-unit-test")

class CoreTests(unittest.TestCase):
    def test_workflow(self):
        calls = Calls()
        client = SimpleNamespace(audio=SimpleNamespace(transcriptions=calls), chat=SimpleNamespace(completions=calls))
        q = transcribe(client, "record.wav", recording(), shared=True)
        self.assertEqual(q, "What is machine learning?")
        self.assertEqual(calls.params["model"], "whisper-large-v3-turbo")
        answer = generate_answer(client, q, [], "English", "openai/gpt-oss-20b")
        self.assertIn("learn", answer)
        self.assertEqual(calls.params["messages"][-1]["content"], q)
        self.assertTrue(generate_speech(answer, "English", factory=FakeTTS))
    def test_invalid_input(self):
        with self.assertRaises(UserFacingError): validate_question(" ")
        with self.assertRaises(UserFacingError): validate_question("a"*2001)
        with self.assertRaises(UserFacingError): validate_audio("record.wav", b"invalid")
        with self.assertRaises(UserFacingError): validate_audio("sample.mp3", b"fake", shared=True)
    def test_rate_limit(self):
        budget=SharedBudget(hourly_limit=2)
        self.assertTrue(budget.reserve()); self.assertTrue(budget.reserve()); self.assertFalse(budget.reserve())
    def test_provider_error(self):
        class Broken:
            def create(self, **kwargs):
                error=RuntimeError("secret credential must not appear"); error.status_code=401; raise error
        client=SimpleNamespace(chat=SimpleNamespace(completions=Broken()))
        with self.assertRaises(UserFacingError) as error:
            generate_answer(client, "Hello", [], "English", "openai/gpt-oss-20b")
        self.assertNotIn("secret credential", str(error.exception))
    def test_speech_failure(self):
        class BrokenTTS:
            def __init__(self, **kwargs): raise RuntimeError("service unavailable")
        with self.assertRaises(UserFacingError):
            generate_speech("Hello", "English", factory=BrokenTTS)

if __name__ == "__main__":
    unittest.main()
