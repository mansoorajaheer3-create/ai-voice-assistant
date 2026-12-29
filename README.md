# AI Voice Assistant

**Live application:** [Open AI Voice Assistant](https://mansoora-ai-voice-assistant.streamlit.app/)

A Python and Streamlit application by Mansoora J that turns spoken or written questions into AI-generated text and optional spoken answers. It supports microphone recording, audio uploads, typed questions, conversation context, playback, downloadable MP3 responses, and English, Tamil, or Hindi answers.

## Architecture

```mermaid
flowchart LR
    A[Microphone or uploaded audio] --> B[Whisper Large v3 Turbo via Groq]
    B --> C[Question text]
    X[Typed question] --> C
    C --> D[Groq LLM]
    D --> E[Text response]
    E --> F[gTTS]
    F --> G[Audio playback and download]
```

## Run locally

1. Create a Groq API key at <https://console.groq.com/keys>. Keep the key private.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and set `GROQ_API_KEY`, or enter your key in the application's password input.
5. Start the application:

   ```bash
   streamlit run app.py
   ```

## Deploy to Streamlit Community Cloud

1. Sign in to <https://share.streamlit.io/> with your GitHub-connected account.
2. Create an app from this repository, branch `main`, entry point `app.py`.
3. Deploy. Without a configured key, visitors can open the app and enter their own Groq API key privately.
4. To enable a shared demo for visitors, set these values in **Advanced settings → Secrets** (or in the deployed app's settings):

   ```toml
   GROQ_API_KEY = "YOUR_PRIVATE_KEY"
   GROQ_CHAT_MODEL = "openai/gpt-oss-20b"
   PUBLIC_DEMO_REQUESTS_PER_HOUR = "20"
   ```

   Never commit `.env` or a secrets file. A public, shared key allows visitors to consume your provider usage. The app limits shared requests in each server process; also configure appropriate quotas or spend limits in Groq. Provider usage charges and quotas depend on your Groq account. The owner can remove the shared secret at any time, leaving the visitor-key option available.

## Technologies

- Python, Streamlit and Groq SDK
- Whisper Large v3 Turbo speech-to-text
- Groq-hosted LLM (configurable; defaults to `openai/gpt-oss-20b`)
- gTTS text-to-speech
- dotenv for local configuration

## Project structure

- `app.py` — web application and conversation UI
- `assistant_core.py` — validation, service calls, error handling and shared-demo request limits
- `requirements.txt` — Python dependencies
- `.env.example` — safe configuration template
- `test_core.py` — offline tests using mocked API responses

## Testing and limitations

Run `python -m unittest test_core.py` for offline tests. A real end-to-end test requires a valid Groq key, network connectivity to Groq and the gTTS service, and browser microphone permission. Audio from the shared demo is limited to WAV or microphone recordings up to two minutes. A failed voice conversion retains the generated text and allows retrying speech without repeating AI generation. The app does not store conversation history permanently. Audio/question content is processed by Groq; generated text is passed to gTTS when audio is enabled. Do not submit sensitive data.
