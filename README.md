# AI Voice Assistant

An AI-powered voice assistant built using Python that allows users to ask questions through voice and receive intelligent responses in both text and audio format.

## Project Overview

This project demonstrates an end-to-end voice AI pipeline that combines Speech-to-Text, Natural Language Processing, Large Language Model response generation, and Text-to-Speech.

The application allows a user to:

- Record a question using a microphone
- Convert speech into text using Whisper
- Generate an AI response using a Groq-hosted Large Language Model
- Convert the AI response into speech using gTTS
- Play the voice response inside the application

## How It Works

Voice Input
↓
Speech-to-Text using Whisper
↓
AI Response using LLM
↓
Text-to-Speech using gTTS
↓
Spoken Response

## Technologies Used

- Python
- Streamlit
- Groq
- Whisper
- Large Language Model
- gTTS
- python-dotenv
- VS Code
- GitHub

## Features

- Voice-based user interaction
- Speech-to-Text transcription
- AI-powered response generation
- Text-to-Speech output
- Simple web-based interface
- Basic input validation
- API error handling

## Project Structure

```text
ai-voice-assistant/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── screenshots/
│   ├── voice_input.png
│   ├── voice_response.png
│   └── project_workflow.png
│
└── docs/
    └── project_report.pdf
