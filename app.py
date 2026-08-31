import os
import tempfile

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS

load_dotenv()

st.set_page_config(
    page_title="AI Voice Assistant",
    page_icon="🎙️",
    layout="centered"
)

st.title("🎙️ AI Voice Assistant")

st.write(
    "Ask a question using your voice, "
    "and the AI assistant will respond."
)

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("GROQ_API_KEY is not configured.")
    st.stop()

client = Groq(api_key=api_key)

audio_value = st.audio_input("Record your question")

if audio_value is not None:

    st.audio(audio_value)

    # Speech to Text
    with st.spinner("Transcribing your voice..."):

        try:
            audio_bytes = audio_value.getvalue()

            transcription = client.audio.transcriptions.create(
                file=("voice.wav", audio_bytes),
                model="whisper-large-v3-turbo",
                language="en",
                response_format="json",
                temperature=0.0
            )

            question = (transcription.text or "").strip()

        except Exception as e:
            st.error(f"Speech-to-text failed: {e}")
            st.stop()

    if not question:
        st.warning(
            "No speech was detected. "
            "Please record a clear question."
        )
        st.stop()

    st.subheader("You asked")
    st.write(question)

    # AI Response
    with st.spinner("Generating AI response..."):

        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful AI voice assistant. "
                            "Answer clearly and concisely using "
                            "simple language. Keep responses "
                            "suitable for spoken output."
                        )
                    },
                    {
                        "role": "user",
                        "content": question
                    }
                ],
                temperature=0.3
            )

            answer = (
                response.choices[0].message.content or ""
            ).strip()

        except Exception as e:
            st.error(f"AI response failed: {e}")
            st.stop()

    if not answer:
        st.warning("The AI returned an empty response.")
        st.stop()

    st.subheader("AI Assistant")
    st.write(answer)

    # Text to Speech
    with st.spinner("Generating voice response..."):

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".mp3",
                delete=False
            ) as temp_audio:

                output_path = temp_audio.name

            gTTS(
                text=answer,
                lang="en"
            ).save(output_path)

            with open(output_path, "rb") as audio_file:
                audio_bytes = audio_file.read()

            st.audio(
                audio_bytes,
                format="audio/mp3"
            )

        except Exception as e:
            st.error(f"Text-to-speech failed: {e}")

        finally:
            if os.path.exists(output_path):
                os.remove(output_path)
