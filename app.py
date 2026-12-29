"""Streamlit interface for the AI Voice Assistant."""
from __future__ import annotations
import os
from time import monotonic

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from assistant_core import (
    DEFAULT_CHAT_MODEL, LANGUAGES, SharedBudget, UserFacingError,
    generate_answer, generate_speech, transcribe, validate_audio, validate_question,
)

load_dotenv()
st.set_page_config(page_title="AI Voice Assistant", page_icon="🎙️", layout="wide")


def setting(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    if value:
        return value
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


st.markdown("""
<style>
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] { background: #122637; color: #eff6fb; }
    [data-testid="stSidebar"] :is(h1,h2,h3,p,label,span,small) { color: #eff6fb; }
    [data-testid="stSidebar"] input { color: #102435; }
    .block-container { max-width: 1060px; padding-top: 2.65rem; padding-bottom: 2.5rem; }
    .project-header { padding: 1.55rem 1.8rem; border-radius: 17px; margin-bottom: 1.3rem;
      background: linear-gradient(115deg,#122637,#0f6673); color: #fff; }
    .project-header h1 { color: #fff; margin: 0; font-weight: 750; font-size: clamp(1.65rem,4vw,2.5rem); }
    .project-header p { color: #cde9ec; margin: .55rem 0 0; font-size: 1.02rem; }
    [data-testid="stChatMessage"] { background: white; border: 1px solid #e6ebf0;
      border-radius: 14px; margin-bottom: .55rem; padding: .9rem; }
    [data-testid="stButton"] button[kind="primary"] { background: #0f737c; border-color: #0f737c; }
    [data-testid="stButton"] button[kind="primary"]:hover { background: #0b5964; border-color: #0b5964; }
</style>
<div class="project-header"><h1>AI Voice Assistant</h1>
<p>Ask naturally. Get intelligent answers in text and speech.</p></div>
""", unsafe_allow_html=True)

if "turns" not in st.session_state:
    st.session_state.turns = []
if "input_id" not in st.session_state:
    st.session_state.input_id = 0
if "last_shared_request" not in st.session_state:
    st.session_state.last_shared_request = -1e9


@st.cache_resource
def shared_budget(limit: int):
    return SharedBudget(hourly_limit=limit)


server_key = setting("GROQ_API_KEY").strip()
chat_model = setting("GROQ_CHAT_MODEL", DEFAULT_CHAT_MODEL).strip() or DEFAULT_CHAT_MODEL
try:
    shared_limit = max(1, min(100, int(setting("PUBLIC_DEMO_REQUESTS_PER_HOUR", "20"))))
except ValueError:
    shared_limit = 20

with st.sidebar:
    st.header("Assistant settings")
    personal_key = st.text_input(
        "Your Groq API key", type="password",
        help="Optional if a key is configured by the owner. This is kept only in the current session and sent to Groq.",
        key="groq_key_input",
    ).strip()
    if personal_key:
        st.caption("Using your API key. Validity is checked when you send a question.")
    elif server_key:
        st.caption(f"Shared demo key available · {shared_limit} requests/hour across visitors.")
    else:
        st.warning("A Groq API key is required for real AI responses.")
        st.link_button("Create a Groq API key", "https://console.groq.com/keys")
    st.divider()
    language = st.selectbox("Response language", list(LANGUAGES.keys()))
    voice_enabled = st.toggle("Generate spoken answers", value=True)
    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.turns = []
        st.session_state.input_id += 1
        st.rerun()
    st.caption("Voice recognition: Whisper Large v3 Turbo")
    st.caption("AI responses: Groq")
    st.caption("Speech output: gTTS")

api_key = personal_key or server_key
using_shared = bool(not personal_key and server_key)
if api_key:
    st.success("Ready to ask a question.")
else:
    st.info("Enter a Groq API key in the sidebar to activate speech recognition and real AI responses. No key is stored in the GitHub repository.")

with st.expander("How your data is processed"):
    st.write("Your recording or question is sent to Groq to transcribe or generate a response. "
             "If spoken answers are enabled, the answer text is also sent to the text-to-speech service used by gTTS. "
             "Conversation history is kept in the current browser session on the Streamlit server, not saved to a project database. "
             "Do not submit private or sensitive information.")

st.subheader("Conversation")
if not st.session_state.turns:
    st.caption("Your conversation will appear here. Try a short question, such as “How do neural networks learn?”")

for index, turn in enumerate(st.session_state.turns):
    with st.chat_message("user", avatar="👤"):
        st.write(turn["question"])
    with st.chat_message("assistant", avatar="🎙️"):
        st.write(turn["answer"])
        if turn.get("audio"):
            st.audio(turn["audio"], format="audio/mp3")
            st.download_button("Download audio", turn["audio"], file_name="assistant-response.mp3",
                               mime="audio/mpeg", key=f"download_{index}")
        elif turn.get("speech_error"):
            st.warning(turn["speech_error"])
            if st.button("Retry voice playback", key=f"retry_{index}"):
                try:
                    with st.spinner("Generating audio…"):
                        turn["audio"] = generate_speech(turn["answer"], turn["language"])
                    turn["speech_error"] = ""
                    st.rerun()
                except UserFacingError as exc:
                    st.warning(str(exc))

st.subheader("Ask a question")
mode = st.radio("Input method", ["Microphone", "Type a question", "Upload audio"], horizontal=True)
epoch = st.session_state.input_id
recording = None
typed = ""
if mode == "Microphone":
    recording = st.audio_input("Record your voice", key=f"microphone_{epoch}")
    st.caption("Speak clearly, up to 2 minutes. Allow microphone access if your browser asks.")
elif mode == "Type a question":
    typed = st.text_area("Your question", placeholder="Ask me anything…", max_chars=2000, height=110, key=f"text_{epoch}")
else:
    recording = st.file_uploader("Choose an audio recording", type=["wav", "mp3", "m4a", "ogg", "webm", "flac", "mp4"], key=f"upload_{epoch}")
    st.caption("Maximum 6 MB. The shared demo accepts WAV files up to 2 minutes.")

has_input = bool(typed.strip()) if mode == "Type a question" else recording is not None
if st.button("Ask assistant", type="primary", use_container_width=True, disabled=not (api_key and has_input)):
    try:
        data = None
        filename = ""
        if mode == "Type a question":
            question = validate_question(typed)
        else:
            filename = "recording.wav" if mode == "Microphone" else recording.name
            data = recording.getvalue()
            validate_audio(filename, data, shared=using_shared)

        if using_shared:
            if monotonic() - st.session_state.last_shared_request < 8:
                raise UserFacingError("Please wait a few seconds before sending another shared-demo question.")
            if not shared_budget(shared_limit).reserve():
                raise UserFacingError("The shared public demo is at its hourly limit. Try later or enter your own Groq key.")
            st.session_state.last_shared_request = monotonic()

        client = Groq(api_key=api_key, timeout=30.0, max_retries=1)
        if data is not None:
            with st.spinner("Transcribing your voice with Whisper…"):
                question = transcribe(client, filename, data, shared=using_shared)

        with st.spinner("Generating an AI response…"):
            answer = generate_answer(client, question, st.session_state.turns, language, chat_model)

        output_audio = None
        speech_error = ""
        if voice_enabled:
            try:
                with st.spinner("Generating the spoken response…"):
                    output_audio = generate_speech(answer, language)
            except UserFacingError as exc:
                speech_error = str(exc)

        st.session_state.turns.append({
            "question": question, "answer": answer, "audio": output_audio,
            "speech_error": speech_error, "language": language,
        })
        st.session_state.turns = st.session_state.turns[-8:]
        st.session_state.input_id += 1
        st.rerun()
    except UserFacingError as exc:
        st.error(str(exc))
    except Exception:
        st.error("The request could not be completed. Please check your API key and connection, then try again.")

st.divider()
st.caption("AI Voice Assistant · Developed by Mansoora J · Python, Streamlit, Groq, Whisper and gTTS")
