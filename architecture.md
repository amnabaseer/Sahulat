# Sahulat AI – System Architecture

This document explains how **Sahulat AI** turns natural-language text and voice requests in English, Roman Urdu, and Urdu into verified, dataset-grounded demo service bookings.

## End-to-End Architecture Diagram

```mermaid
flowchart TD
    U["User (Text or Voice in English / Roman Urdu / Urdu)"] --> UI["Streamlit Interface (app.py)"]
    UI --> IO["Text / Voice Input Processing (voice_assistant.py + Groq Whisper)"]
    IO --> LLM["Groq LLM (openai/gpt-oss-20b via ai_agent.py)"]
    LLM --> TOOLS["Python Agent Tools (booking_tools.py)"]
    TOOLS --> SEARCH["Provider Search (search_providers)"]
    SEARCH --> AVAIL["Availability Checking (check_availability)"]
    AVAIL --> REC["Recommendations (recommend_providers)"]
    REC --> UI
    UI --> APPROVE["Explicit User Approval (Booking Summary + Confirm Button)"]
    APPROVE --> SAVE["save_booking_request()"]
    SAVE --> JSON["JSON Booking Storage (storage/booking_history.json)"]
    JSON --> CONF["Booking Confirmation + Optional Spoken Response"]
```

## Module Responsibilities

### 1. `app.py` (Streamlit Interface)
- Renders the **SAHULAT AI** user interface with a green-and-white theme.
- Manages `st.session_state` for chat messages, voice transcripts, recommendations, selected provider, and booking confirmations.
- Displays recommended provider cards with real ratings, verification status, years of experience, PKR price ranges, and open slots.
- Enforces **explicit user approval** via the **Confirm & Save Booking Request** button before calling `save_booking_request()`.
- Displays saved demo booking history and browser-based spoken responses.

### 2. `utils/data_loader.py` (Dataset Loader & Validator)
- Loads `data/services.csv`, `data/providers.csv`, and `data/provider_availability.csv` using Pandas.
- Optionally reads `data/bookings_lookup.xlsx` using Pandas with the `openpyxl` engine without altering original files.
- Validates required columns, cleans whitespace/types, and raises `DataLoadError` with user-friendly messages if files are missing or malformed.

### 3. `utils/booking_tools.py` (Real Python Agent Tools & Storage)
- **Normalization helpers**: Maps Roman Urdu, Urdu, and spelling variations (e.g., `bijli wala`, `plamber`, `Defence`, `kal`) to exact dataset values.
- **`search_providers(service_name, area)`**: Matches services in `services.csv` and filters providers in `providers.csv` serving the requested area.
- **`check_availability(provider_id, date)`**: Checks `provider_availability.csv` for open time slots and excludes slots already saved in `storage/booking_history.json`.
- **`recommend_providers(service_name, area, date, preferred_time)`**: Combines search and availability checking, ranks providers by time match, verification status, rating, and experience, and explains each recommendation.
- **`save_booking_request(provider_id, service_id, date, slot, ...)`**: Requires `user_approved=True`, re-verifies provider/service/slot validity, prevents duplicates, generates a unique `SAH-...` request ID, and writes to `storage/booking_history.json`.
- **`get_booking_history()`**: Reads saved demo requests safely and handles missing or corrupted JSON files gracefully.

### 4. `utils/ai_agent.py` (Groq Tool-Calling Agent)
- Connects directly to the Groq SDK using `GROQ_API_KEY` and `GROQ_MODEL` (`openai/gpt-oss-20b`).
- Detects the user's language (`English`, `Roman Urdu`, or `Urdu`) and builds a grounded system prompt from live dataset metadata.
- Uses genuine Groq tool calling (`tool_choice="auto"`) to invoke Python functions in `booking_tools.py` rather than fabricating providers or slots.
- Never saves bookings on its own; only returns grounded recommendations and guides the user to confirm in the UI.

### 5. `utils/voice_assistant.py` (Speech-to-Text & Speech Output)
- **Voice Input**: Transcribes audio recordings from Streamlit's `st.audio_input` using Groq's `whisper-large-v3-turbo` model (`WHISPER_MODEL`), supporting English and Urdu.
- **Voice Output**: Generates an embedded Browser Speech Synthesis control (`window.speechSynthesis`) that selects an English or Urdu voice when available and honestly falls back to text when a browser lacks Urdu voice support.

### 6. `storage/booking_history.json` (Local Demo Storage)
- Stores approved demo booking requests in JSON format so booking history persists across app refreshes during the hackathon demo.

### 7. `tests/test_booking.py` (Automated Pytest Suite)
- Verifies dataset loading, Roman Urdu normalization, valid booking with approval enforcement, unavailable/no-match handling, mocked Groq tool calling, incomplete request clarification, invalid dates/slots, corrupted JSON recovery, missing API keys, API errors, and voice transcription/TTS fallback.

