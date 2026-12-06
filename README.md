# Sahulat AI – Smart Booking Assistant

Sahulat AI is a multilingual, voice-enabled AI booking assistant designed to help users find service providers and check their availability through natural conversations.

Users can interact in English, Roman Urdu, or Urdu using text or voice.

## Features

- Multilingual AI chat
- Voice input using Whisper speech recognition
- AI-powered provider recommendations
- Real-time tool calling with Python functions
- Provider availability checking
- Booking confirmation with user approval
- Booking history using JSON storage
- Optional voice responses

## Technologies Used

- Python
- Streamlit
- Groq API
- GPT-OSS-20B
- Whisper Large V3 Turbo
- Pandas
- JSON
- pytest

## How It Works

1. User enters a service request through text or voice.
2. AI understands the requested service, location, and date.
3. Python tools search providers and check availability.
4. Suitable providers and available slots are displayed.
5. User selects a slot and confirms the booking request.
6. The request is saved in booking history.

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd Sahulat-AI
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Setup

Create a `.env` file in the project folder:

```env
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-20b
WHISPER_MODEL=whisper-large-v3-turbo
```

## Run the Application

```bash
streamlit run app.py
```

## Run Tests

```bash
pytest -v
```

## Project Data

The project uses synthetic datasets for:
- Services
- Service providers
- Provider availability

All bookings are demo requests stored locally. No real appointments or payments are processed.

## Future Improvements

- Database integration
- WhatsApp and SMS notifications
- User authentication
- Extended provider availability

## AI Assistance

Antigravity was used as an AI coding assistant during development. Groq API powers the language model and speech recognition.

---

**Project:** Sahulat AI  
**Category:** Agentic AI  
**Location Focus:** Karachi, Pakistan
