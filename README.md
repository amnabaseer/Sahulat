# SAHULAT AI – Smart Voice-Enabled AI Booking Assistant

> **Your Smart Everyday Service Booking Assistant**  
> A multilingual, voice-enabled Agentic AI booking assistant built for everyday home, health, utility, and education services in Karachi, Pakistan.

---

## 1. Project Title
**SAHULAT – Smart Voice-Enabled AI Booking Assistant**

## 2. Project Overview
Sahulat AI lets users book everyday services through natural conversations in **English**, **Roman Urdu**, **Spoken Urdu**, and **Spoken English**. Instead of relying on rigid forms or hallucinated LLM responses, the AI agent genuinely invokes Python tools to query actual provider and availability datasets, recommends suitable providers, waits for explicit user confirmation, and saves verified demo booking requests to local JSON storage.

## 3. Problem Statement
Booking everyday services (electricians, plumbers, AC technicians, doctors, tutors) in Pakistan often requires navigating English-only forms or making multiple phone calls. Many users prefer expressing requests naturally in Roman Urdu or spoken Urdu/English (e.g., *"Mujhe kal DHA mein electrician chahiye"*), while also needing reliable availability checks rather than guesswork.

## 4. Proposed Solution
Sahulat AI combines **Groq's `openai/gpt-oss-20b` tool-calling LLM**, **Groq `whisper-large-v3-turbo` speech recognition**, **Pandas dataset tools**, and a **Streamlit web interface** into a unified booking workflow:
- Understands natural text and voice requests in English, Roman Urdu, and Urdu.
- Normalizes local service names (e.g., *bijli wala* → *Electrician*) and Karachi areas (e.g., *Defence* → *DHA*).
- Calls real Python tools to check matching providers and open time slots.
- Requires explicit user confirmation before saving a demo booking request.

## 5. Objectives
1. Turn natural multilingual text and voice requests into verifiable booking actions.
2. Prevent AI hallucinations by grounding every provider, rating, price range, and slot in real CSV data.
3. Enforce human-in-the-loop approval before saving any booking request.
4. Provide a clean, beginner-friendly Python codebase suitable for hackathon demonstration and explanation.

## 6. Main Features
- **Multilingual AI Chat**: Understands English, Roman Urdu, and Urdu, asking short clarifications when service, area, or date is missing.
- **Genuine Groq Tool Calling**: Executes `search_providers`, `check_availability`, and `recommend_providers` against real datasets.
- **Voice Input & Editable Preview**: Record Urdu or English audio in the browser, transcribe with Whisper, edit if needed, and send to the same agent.
- **Browser Voice Output**: Optional *Speak Response* playback using the Browser Speech Synthesis API with honest text fallback when Urdu voices are unavailable.
- **Provider Recommendation Cards**: Displays verified status, rating, years of experience, PKR price range, areas served, and available slots.
- **Explicit Approval & JSON Persistence**: Saves confirmed demo requests with unique `SAH-...` IDs in `storage/booking_history.json` and prevents duplicate slot bookings.

## 7. Input and Output
- **Inputs**:
  - Natural-language text requests (English, Roman Urdu, Urdu)
  - Spoken audio recordings via microphone (Urdu or English)
  - Provider, date, time slot selection, and explicit confirmation click
- **Outputs**:
  - Grounded conversational responses and clarification questions
  - Ranked provider recommendation cards with real open time slots
  - Saved demo booking confirmation (`request_id`, provider, service, area, date, slot, status)
  - Optional spoken audio response via Browser Speech Synthesis

## 8. Project Category
**Agentic AI – Booking Assistant**

## 9. Technology Stack
- **Backend & Language**: Python, Pandas
- **Frontend**: Streamlit
- **AI Provider & SDK**: Groq API (`groq` Python SDK)
- **Dataset Formats**: CSV and Excel (`openpyxl`)
- **Storage**: Local JSON (`storage/booking_history.json`)
- **Environment Management**: `python-dotenv`
- **Testing**: `pytest`

## 10. AI Models and APIs
- **Main Reasoning & Tool-Calling LLM**: `openai/gpt-oss-20b` (via Groq Chat Completions API)
- **Speech-to-Text Model**: `whisper-large-v3-turbo` (via Groq Audio Transcriptions API)
- **Text-to-Speech**: Browser `window.speechSynthesis` API (client-side, with text fallback)

## 11. Dataset Details
> **Note:** All datasets inside `data/` are **synthetic hackathon data** provided for demonstration. No real people, real appointments, or real payments are involved.

Core booking datasets used by the main workflow:
- `data/services.csv` (17 rows): Service catalog (`service_id`, `category`, `service_name`, `min_price_pkr`, `max_price_pkr`).
- `data/providers.csv` (180 rows): Service providers (`provider_id`, `provider_name`, `service_id`, `category`, `areas_served`, `rating_avg`, `years_experience`, `verified`, `joined_date`).
- `data/provider_availability.csv` (3,166 rows): Available time slots (`provider_id`, `date`, `slot`) covering `2026-12-06` to `2026-12-12` across slots `09:00`, `11:00`, `13:00`, `15:00`, `17:00`, `19:00`.

Optional reference files in `data/`:
- `data/bookings_lookup.xlsx`: Sample historical booking lookup workbook (loaded with `pd.read_excel(..., engine="openpyxl")` when inspected).
- `data/customers.csv`: Synthetic customer data (kept private and excluded from public UI display).

## 12. Dataset Relationships
- `providers.service_id` → `services.service_id` (links each provider to their service category and PKR price range)
- `provider_availability.provider_id` → `providers.provider_id` (links providers to their open dates and time slots)
- `providers.areas_served` contains semicolon-separated (`;`) Karachi neighborhoods (e.g., `PECHS;Clifton;DHA;North Nazimabad`).

## 13. Project Architecture
See [architecture.md](architecture.md) for the complete Mermaid workflow diagram and module-by-module responsibilities.

## 14. Complete Workflow
1. User clicks a compact service shortcut, enters a text request (pressing Enter), or records a voice message.
2. When a recording stops, `whisper-large-v3-turbo` automatically transcribes the audio and shows an editable preview with a **Send to assistant** button.
3. `openai/gpt-oss-20b` extracts service, area, date, and time preferences (or asks a short follow-up question if details are missing).
4. The AI agent calls `recommend_providers` / `search_providers` / `check_availability` in `utils/booking_tools.py`.
5. Matching available providers are displayed as clean cards with clickable time-slot buttons.
6. User clicks a time slot, reviews the booking summary, and clicks **Confirm Booking Request**.
7. `save_booking_request()` re-validates availability, prevents duplicates, and writes the demo request to `storage/booking_history.json`.
8. Confirmation and updated history appear in the **Booking History** tab, with optional Browser Speech Synthesis playback.

## 15. Folder Structure
```text
Sahulat AI Assistant/
├── app.py                        # Streamlit web interface
├── requirements.txt              # Python package dependencies
├── README.md                     # Project documentation
├── architecture.md               # Mermaid diagram & module architecture
├── .env.example                  # Sample environment variables template
├── .gitignore                    # Ignored files (.env, .venv, history, etc.)
├── .streamlit/
│   └── config.toml               # Green-and-white Streamlit theme
├── data/
│   ├── services.csv              # Core service catalog
│   ├── providers.csv             # Core provider profiles
│   ├── provider_availability.csv # Core slot availability
│   ├── bookings_lookup.xlsx      # Optional Excel lookup workbook
│   └── README.md                 # Dataset description
├── storage/
│   └── booking_history.json      # Saved demo booking requests
├── tests/
│   └── test_booking.py           # Automated pytest unit & integration tests
└── utils/
    ├── __init__.py
    ├── data_loader.py            # CSV/Excel loading & validation
    ├── booking_tools.py          # Search, availability, recommend, save, history
    ├── ai_agent.py               # Groq tool-calling agent
    └── voice_assistant.py        # Whisper STT & Browser TTS widget
```

## 16. Virtual Environment Setup
Activate your existing `.venv` virtual environment in Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
*(Or if creating a new environment from scratch: `python -m venv .venv`)*

## 17. Package Installation
With `.venv` activated, install the required packages:
```powershell
pip install -r requirements.txt
```

## 18. Environment Variable Configuration
Copy `.env.example` to `.env` and fill in your values:
```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
WHISPER_MODEL=whisper-large-v3-turbo
```
> Never commit your `.env` file or share your real `GROQ_API_KEY`.

## 19. API Key Instructions
1. Sign in at [https://console.groq.com](https://console.groq.com).
2. Open **API Keys** and create a new key.
3. Paste the key into your local `.env` file as `GROQ_API_KEY=...`.

## 20. Application Execution Commands
Run the Streamlit app from the project root:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
*(Or with `.venv` activated: `streamlit run app.py`)*

## 21. Testing Instructions
Run the automated test suite (uses mocked Groq API responses so no paid API calls are needed during tests):
```powershell
.\.venv\Scripts\pytest.exe -v
```

## 22. Actual Test Results
Last executed test run (`pytest -v`):
- **15 passed, 0 failed** in 9.84s:
  - `test_core_datasets_and_optional_excel_load` — PASSED
  - `test_missing_csv_raises_data_load_error` — PASSED
  - `test_roman_urdu_and_area_normalization` — PASSED
  - `test_valid_booking_workflow` — PASSED
  - `test_no_matching_provider` — PASSED
  - `test_incomplete_request_asks_clarification` — PASSED
  - `test_mocked_agent_executes_real_python_tools` — PASSED
  - `test_invalid_date_and_unavailable_slot` — PASSED
  - `test_corrupted_booking_history_json` — PASSED
  - `test_missing_api_key_handled_gracefully` — PASSED
  - `test_api_failure_handled_gracefully` — PASSED
  - `test_voice_transcription_and_tts_fallback` — PASSED
  - `test_time_of_day_preference_ranking` — PASSED
  - `test_sequential_search_and_availability_tool_assembly` — PASSED
  - `test_streamlit_ui_booking_flow` — PASSED

## 23. Known Limitations
- **Synthetic Availability Window**: The hackathon dataset only includes availability slots from `2026-12-06` to `2026-12-12`. Requests for dates outside this window will report no open slots.
- **Demo Booking Storage**: Saved requests are local demo records in `storage/booking_history.json`, not live provider dispatches or payment transactions.
- **Browser Urdu Voice Support**: Browser Speech Synthesis depends on voices installed in the user's OS/browser; if an Urdu voice (`ur-PK`) is missing, Sahulat AI notifies the user and displays the text response instead.

## 24. Future Improvements
- Integrate a real database (PostgreSQL/SQLite) for multi-user concurrency.
- Add real-time SMS/WhatsApp notifications for provider confirmations.
- Support live calendar integration beyond the 7-day hackathon dataset window.
- Add user authentication and customer review submission after completed services.

## 25. AI Assistance Declaration
- **Antigravity** was used as an AI coding assistant during development to help structure, implement, test, and document the codebase.
- **Groq API** powers the runtime `openai/gpt-oss-20b` tool-calling booking agent and `whisper-large-v3-turbo` voice transcription.

